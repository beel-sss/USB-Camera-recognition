"""Tkinter GUI: realtime recognition + model training workflow with visualization."""

from __future__ import annotations

import csv
import datetime as dt
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageTk

from .camera_module import CameraCapture, CameraProbeResult, enumerate_cameras, run_preview_loop
from .config_loader import ItemsCatalog, ItemRecord, load_merged_app_config
from .mes_hooks import MesSignal, MesStub
from .output_module import RecognitionOutcome, pick_best_detection
from .train_workflow import generate_dataset_yaml, save_yaml
from .yolo_module import YoloEngine, Detection

HELP_TEXT = """新手操作流程

1) 实时识别模式（新增）
- 先检测摄像头，再打开摄像头。
- 点击"▶ 启动实时识别"按钮开启多目标实时检测。
- 在ROI识别区域内可同时识别多个目标，每个目标显示"物品名称 类别索引"（如"黄芪 30"）。
- 点击"⏹ 停止实时识别"按钮停止检测。

2) 实时检测叠加
- 开启"实时检测叠加"可在画面上看到检测框和置信度百分比。
- 与实时识别模式的区别：此模式显示置信度，不显示类别索引。

3) 识别区域（ROI）
- 点击"绘制识别区域"进入绘制模式，在画面上拖拽鼠标框选检测范围。
- 设置后"拍照并识别"和"实时识别模式"将仅在框选区域内进行检测。
- 采集模式不受影响，始终使用完整画面拍照+标注。
- 点击"清除区域"可恢复为全图识别。

4) 采集模式（推荐）
- 点击"进入采集模式"或按 Ctrl+Enter 进入。
- 使用下拉框或 ↑↓←→ 键切换要标注的物品类型。
- 按 Space 自动拍照并弹出框选窗口。
- 框选目标后按 Enter 确认，自动保存样本。
- 按 ESC 退出采集模式。

5) 创建训练任务
- 在"模型与训练"点击"新建训练任务"。
- 使用采集模式快速采集多张样本。
- 采集完成后点击"生成任务数据配置"，再点击"训练当前任务模型"。

6) 物品管理
- 在"物品管理"标签页可添加/删除物品类型。
- 修改后需重新训练模型才能生效。

7) 识别参数设置
- **识别置信度**（范围：0.05-0.95）：
  - 置信度越高，识别越严格，只有高可信度的检测结果才会显示。
  - 置信度越低，检测结果越多，但可能包含误识别。
  - 默认值：0.35
  
- **IoU阈值**（范围：0.05-0.95）：
  - IoU（交并比）用于过滤重叠的检测框。
  - IoU阈值越低，过滤越严格，同一物品只会显示一个检测框。
  - IoU阈值越高，允许更多重叠的检测框存在。
  - 如果一个物品显示多个检测框，可尝试降低此值（如0.3）。
  - 默认值：0.5

8) 快捷键
- Space: 拍照/采集
- ESC: 关闭摄像头/退出采集模式
- Ctrl+Enter: 进入/退出采集模式
- ↑/↓/←/→: 采集模式下切换物品种类
- Ctrl+S: 保存配置
- Ctrl+N: 新建训练任务
- F1: 显示帮助

9) 训练进度
- 训练时会显示预估剩余时间（基于最近几个epoch的平均速度）
- 数据量不足时会弹出警告提示

10) 自动模型命名
- 训练结束后，会自动复制 best.pt 到 models/model_YYYYmmdd_HHMMSS.pt
- 新模型会自动加载，并可在实时识别中切换。

11) Modbus连拍模式（工业通信）
- 当FANUC机器人通过寄存器40701触发拍照时，系统自动进入连拍模式。
- 连拍5次，每次间隔200ms，记录5个识别结果（物品ID）。
- 使用**众数算法**取最优值（出现次数最多的ID）发送到Modbus寄存器。
- 例如：连拍5次得到 [1, 1, 1, 2, 3] → 发送 ID=1（因为1出现3次最多）。
- 连拍模式下**不弹出质量检测窗口**，适合自动化产线使用。
"""


def _bgr_to_tk(frame, max_w: int = 1920, max_h: int = 1080):
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    return ImageTk.PhotoImage(image=im), scale


class ConveyorVisionApp:
    def __init__(self, root: tk.Tk, project_root: Path):
        self.root = root
        self.project_root = Path(project_root).resolve()
        self.app_cfg = load_merged_app_config(self.project_root)

        items_rel = self.app_cfg.get("paths", {}).get("items_config", "config/items.yaml")
        self.catalog = ItemsCatalog.from_yaml_path(self.project_root / items_rel)

        cam_cfg = self.app_cfg.get("camera", {})
        self._cam_width = int(cam_cfg.get("width", 1280))
        self._cam_height = int(cam_cfg.get("height", 720))
        self._scan_max = int(cam_cfg.get("scan_max_index", 10))
        self.camera = CameraCapture(
            device_index=int(cam_cfg.get("device_index", 0)),
            width=self._cam_width,
            height=self._cam_height,
        )

        inf_cfg = self.app_cfg.get("inference", {})
        model_rel = Path(str(inf_cfg.get("model_path", "weights/best.pt")))
        model_abs = model_rel if model_rel.is_absolute() else (self.project_root / model_rel)
        self.engine = YoloEngine(model_abs.resolve(), self.catalog)
        self.use_pretrained_fallback = bool(inf_cfg.get("use_pretrained_fallback", False))
        self.fallback = str(inf_cfg.get("fallback_pretrained", "yolov8n.pt") or "").strip()

        save_rel = self.app_cfg.get("paths", {}).get("capture_save_dir", "captures")
        self.capture_dir = self.project_root / save_rel
        self.models_dir = self.project_root / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.current_task_dir: Optional[Path] = None
        self.current_task_dataset_root: Optional[Path] = None
        self._sample_count = 0

        self._photo = None
        self._stop = threading.Event()
        self._preview_thread: Optional[threading.Thread] = None
        self._mes = MesStub()
        self._external_capture_cb: Optional[Callable[[], None]] = None
        self._scanning = threading.Event()
        self._probed: list[CameraProbeResult] = []

        self._training_proc: Optional[subprocess.Popen] = None
        self._training_log_queue: "queue.Queue[str]" = queue.Queue()
        self._training_poll_after: Optional[str] = None
        self._training_best_path: Optional[Path] = None
        self._train_start_time: Optional[float] = None
        self._train_epoch_times: List[float] = []
        self._train_last_epoch_time: Optional[float] = None
        self._quality_popup: Optional[tk.Toplevel] = None

        # 新增：可视化相关状态
        self.var_realtime_detect = tk.BooleanVar(value=False)
        self.var_realtime_mode = tk.BooleanVar(value=False)  # 实时识别模式开关
        self._collect_mode = False
        self._collect_frame: Optional = None
        
        # 导入图片标注模式状态（新增）
        self._import_label_mode: bool = False
        self._import_image_list: List[Path] = []  # 待标注图片列表
        self._import_current_index: int = 0       # 当前图片索引
        self._import_current_image: Optional[np.ndarray] = None  # 当前图片数据
        self._import_total_count: int = 0         # 总图片数
        self._import_labeled_count: int = 0       # 已标注数
        
        self._history_records: List[Dict] = []
        self._frame_counter = 0
        self._detect_interval = 3
        self._last_capture_path: Optional[Path] = None
        self._class_colors = self._generate_class_colors()
        self._model_path_to_display_map: Dict[str, str] = {}
        self.var_model_pick: tk.StringVar = tk.StringVar()
        # 实时识别模式：存储当前检测到的目标
        self._realtime_detections: List[Detection] = []
        self._last_detections: List[Detection] = []  # 上一帧的检测结果，用于避免闪烁
        self._detection_counter = 0  # 用于给检测到的目标编号

        # ROI 识别区域绘制
        self._roi_rect: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) 原图坐标
        self._roi_drawing = False  # 是否处于绘制模式
        self._roi_start: Optional[Tuple[int, int]] = None  # 绘制起点（画布坐标）
        self._roi_temp_id: Optional[int] = None  # 临时矩形 ID
        self._roi_overlay_id: Optional[int] = None  # 确认后的矩形 overlay ID
        self._display_scale: float = 1.0  # Canvas中图像显示比例
        self._frame_scale: float = 1.0  # _bgr_to_tk 的缩放比例（原图→显示用图）
        self._last_frame_size: Tuple[int, int] = (0, 0)  # 最新帧的原始 (w, h)
        
        # Modbus连拍模式
        self._modbus_burst_mode: bool = False  # 是否处于Modbus连拍模式
        self._modbus_burst_results: List[int] = []  # 连拍结果列表（物品ID）
        self._modbus_burst_count: int = 5  # 连拍次数
        self._modbus_burst_current: int = 0  # 当前连拍第几次

        # ★ 新增：连拍图像预览数据（保存最近一次连拍的5帧图像）
        self._burst_preview_images: List[Dict] = []  # 每个元素: {"image": np.ndarray, "item_id": int, "item_name": str, "timestamp": str}
        self._burst_preview_window = None  # 预览窗口引用
        self._canvas_offset: Tuple[int, int] = (0, 0)  # 画布中图像偏移量

        # Modbus & Web API
        self._modbus_server = None
        self._web_api_server = None
        self.var_modbus_enabled = tk.BooleanVar(value=False)
        self.var_webapi_enabled = tk.BooleanVar(value=False)

        self._build_ui()
        self._wire_mes_stub()
        self._bind_shortcuts()
        
        # 智能初始化：检查并准备环境
        self.root.after(500, self._smart_initialize)

    def _generate_class_colors(self) -> Dict[int, tuple]:
        """为每个类别生成唯一颜色"""
        colors = {}
        for item in self.catalog.all_items():
            hue = (item.class_index * 37) % 360
            color = self._hsv_to_rgb(hue, 0.8, 0.9)
            colors[item.class_index] = color
        return colors

    @staticmethod
    def _hsv_to_rgb(h: int, s: float, v: float) -> tuple:
        c = v * s
        x = c * (1 - abs((h / 60) % 2 - 1))
        m = v - c
        if h < 60:
            r, g, b = c, x, 0
        elif h < 120:
            r, g, b = x, c, 0
        elif h < 180:
            r, g, b = 0, c, x
        elif h < 240:
            r, g, b = 0, x, c
        elif h < 300:
            r, g, b = x, 0, c
        else:
            r, g, b = c, 0, x
        return (int((r + m) * 255), int((g + m) * 255), int((b + m) * 255))

    def _get_class_color(self, class_index: int) -> tuple:
        """获取类别颜色"""
        if class_index not in self._class_colors:
            hue = (class_index * 37) % 360
            self._class_colors[class_index] = self._hsv_to_rgb(hue, 0.8, 0.9)
        return self._class_colors[class_index]

    def _analyze_image_quality(self, frame, roi=None) -> dict:
        """分析图片质量，返回各项指标和总体评分"""
        import numpy as np

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        h, w = gray.shape[:2]

        brightness = float(np.mean(gray)) / 255.0
        contrast = float(np.std(gray)) / 128.0
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(laplacian_var / 500.0, 1.0)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = float(np.mean(hsv[:, :, 1])) / 255.0

        scores = {}
        scores["brightness"] = {
            "value": round(brightness, 3),
            "score": self._quality_score(brightness, ideal=0.5, good_range=(0.3, 0.7), bad_range=(0.1, 0.9)),
            "label": "亮度",
            "status": "正常" if 0.25 <= brightness <= 0.75 else ("过暗" if brightness < 0.25 else "过亮")
        }
        scores["contrast"] = {
            "value": round(contrast, 3),
            "score": self._quality_score(contrast, ideal=0.4, good_range=(0.2, 0.6), bad_range=(0.1, 0.8)),
            "label": "对比度",
            "status": "正常" if 0.15 <= contrast <= 0.65 else ("偏低" if contrast < 0.15 else "偏高")
        }
        scores["sharpness"] = {
            "value": round(blur_score, 3),
            "score": blur_score,
            "label": "清晰度",
            "status": "清晰" if blur_score > 0.4 else ("一般" if blur_score > 0.2 else "模糊")
        }
        scores["saturation"] = {
            "value": round(saturation, 3),
            "score": self._quality_score(saturation, ideal=0.45, good_range=(0.25, 0.7), bad_range=(0.1, 0.9)),
            "label": "色彩饱和度",
            "status": "正常" if 0.2 <= saturation <= 0.75 else ("偏淡" if saturation < 0.2 else "偏浓")
        }

        total_score = sum(s["score"] for s in scores.values()) / len(scores)

        if roi is not None:
            rx, ry, rw, rh = [int(v) for v in roi]
            if rw > 1 and rh > 1:
                target_ratio = (rw * rh) / (w * h)
                scores["target_size"] = {
                    "value": round(target_ratio, 3),
                    "score": self._quality_score(target_ratio, ideal=0.25, good_range=(0.1, 0.5), bad_range=(0.03, 0.8)),
                    "label": "目标占比",
                    "status": "合适" if 0.08 <= target_ratio <= 0.5 else ("偏小" if target_ratio < 0.08 else "偏大")
                }
                total_score = sum(s["score"] for s in scores.values()) / len(scores)

        overall = "优秀" if total_score >= 0.8 else ("良好" if total_score >= 0.6 else ("一般" if total_score >= 0.4 else "较差"))
        scores["_overall"] = {"score": round(total_score, 3), "status": overall}

        return scores

    @staticmethod
    def _quality_score(value: float, ideal: float, good_range: tuple, bad_range: tuple) -> float:
        """计算单项质量分数（0-1）"""
        lo_good, hi_good = good_range
        lo_bad, hi_bad = bad_range
        if lo_good <= value <= hi_good:
            return 1.0 - abs(value - ideal) / (hi_good - lo_good) * 0.3
        elif value < lo_bad:
            return max(0, value / lo_bad * 0.3)
        elif value > hi_bad:
            return max(0, (1 - value) / (1 - hi_bad) * 0.3)
        elif value < lo_good:
            return 0.3 + (value - lo_bad) / (lo_good - lo_bad) * 0.7
        else:
            return 0.3 + (hi_bad - value) / (hi_bad - hi_good) * 0.7

    def _load_thumbnail(self, img_path, size=(140, 105)):
        """Load image thumbnail with PIL first, fallback to cv2."""
        import numpy as np

        try:
            from PIL import Image
            img = Image.open(img_path)
            img.thumbnail(size)
            return ImageTk.PhotoImage(img)
        except Exception:
            pass

        try:
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                return None
            h, w = frame.shape[:2]
            scale = min(size[0] / w, size[1] / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            return ImageTk.PhotoImage(pil_img)
        except Exception:
            return None

    def _format_quality_text(self, quality: dict, has_target: bool = False) -> str:
        """格式化质量检测文本"""
        overall = quality.get("_overall", {})
        lines = [f"📊 图片质量: {overall.get('status', '未知')} ({overall.get('score', 0):.0%})"]
        for key in ["brightness", "contrast", "sharpness", "saturation"]:
            if key in quality:
                q = quality[key]
                icon = "✅" if q["score"] >= 0.7 else ("⚠️" if q["score"] >= 0.4 else "❌")
                lines.append(f"  {icon} {q['label']}: {q['status']} ({q['score']:.0%})")
        if has_target and "target_size" in quality:
            q = quality["target_size"]
            icon = "✅" if q["score"] >= 0.7 else ("⚠️" if q["score"] >= 0.4 else "❌")
            lines.append(f"  {icon} {q['label']}: {q['status']} ({q['value']:.1%})")
        return "\n".join(lines)

    def _smart_initialize(self):
        """智能初始化：检查环境并准备就绪"""
        issues = []
        
        # 检查模型文件
        model_path = self._resolve_model_path(self.var_model_path.get())
        if not model_path.exists():
            issues.append("model_missing")
        
        # 检查是否首次运行
        first_run_file = self.project_root / ".first_run_completed"
        is_first_run = not first_run_file.exists()
        
        if issues or is_first_run:
            self._show_welcome_wizard(issues, is_first_run)
        else:
            # 尝试预加载模型（静默失败）
            self._try_silent_model_load()

    def _try_silent_model_load(self):
        """静默尝试加载模型，不显示错误"""
        try:
            path = self._resolve_model_path(self.var_model_path.get())
            if path.exists():
                self.engine.set_weights_path(path)
                fb = self.fallback if self.use_pretrained_fallback else None
                self.engine.load(fallback_pretrained=fb)
                self.model_status_label.config(text=f"✅ 模型已就绪: {path.name}")
        except Exception:
            pass  # 静默处理，用户会在使用时得到友好提示

    def _show_welcome_wizard(self, issues: list, is_first_run: bool):
        """显示欢迎向导"""
        wizard = tk.Toplevel(self.root)
        wizard.title("欢迎使用传送带视觉识别系统")
        wizard.geometry("700x600")
        wizard.transient(self.root)
        wizard.grab_set()
        
        notebook = ttk.Notebook(wizard)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 页面1：欢迎页
        welcome_page = ttk.Frame(notebook, padding=20)
        notebook.add(welcome_page, text=" 欢迎使用 ")
        
        ttk.Label(welcome_page, text="🎉 欢迎使用传送带视觉识别系统！", 
                 font=("Microsoft YaHei UI", 16, "bold")).pack(pady=(20, 10))
        ttk.Label(welcome_page, text="这是一个智能的物品识别工具，可以帮助您：",
                 font=("Microsoft YaHei UI", 11)).pack(pady=(0, 20))
        
        features = [
            "📷 通过摄像头自动识别传送带上的物品",
            "🎯 快速采集训练数据并训练自定义模型",
            "📦 管理可识别的物品类型",
            "📊 查看识别历史和统计数据"
        ]
        for feature in features:
            ttk.Label(welcome_page, text=feature, font=("Microsoft YaHei UI", 10)).pack(anchor="w", padx=40, pady=5)
        
        if is_first_run:
            ttk.Separator(welcome_page, orient="horizontal").pack(fill=tk.X, pady=20)
            ttk.Label(welcome_page, text="检测到这是您第一次使用本程序\n让我们快速完成初始化设置吧！",
                     font=("Microsoft YaHei UI", 10), foreground="blue").pack(pady=10)
        
        # 页面2：问题诊断与解决
        if issues:
            fix_page = ttk.Frame(notebook, padding=20)
            notebook.add(fix_page, text=" ⚠️ 需要设置 ")
            
            ttk.Label(fix_page, text="🔧 系统检测到以下需要解决的问题：",
                     font=("Microsoft YaHei UI", 12, "bold")).pack(pady=(10, 15))
            
            if "model_missing" in issues:
                model_frame = ttk.LabelFrame(fix_page, text="问题1：缺少识别模型", padding=15)
                model_frame.pack(fill=tk.X, pady=10)
                
                ttk.Label(model_frame, 
                         text="❌ 未找到训练好的模型文件 (weights/best.pt)\n\n"
                              "别担心！我们有两种解决方案：",
                         font=("Microsoft YaHei UI", 10), justify="left").pack(anchor="w")
                
                ttk.Separator(model_frame, orient="horizontal").pack(fill=tk.X, pady=10)
                
                sol1_frame = ttk.Frame(model_frame)
                sol1_frame.pack(fill=tk.X, pady=5)
                ttk.Label(sol1_frame, text="方案A：使用基础预训练模型（推荐新手）\n"
                        "   ✅ 可立即开始使用摄像头预览\n"
                        "   ⚠️ 无法识别自定义物品，需先采集训练",
                        font=("Microsoft YaHei UI", 9), foreground="green").pack(side=tk.LEFT, padx=10)
                
                btn_use_pretrained = ttk.Button(sol1_frame, text="一键使用此方案", 
                                                command=lambda: self._apply_solution_a(wizard))
                btn_use_pretrained.pack(side=tk.RIGHT, padx=10)
                
                ttk.Separator(model_frame, orient="horizontal").pack(fill=tk.X, pady=10)
                
                sol2_frame = ttk.Frame(model_frame)
                sol2_frame.pack(fill=tk.X, pady=5)
                ttk.Label(sol2_frame, text="方案B：跳过，稍后自己训练模型\n"
                        "   📚 适合有经验的用户",
                        font=("Microsoft YaHei UI", 9), foreground="orange").pack(side=tk.LEFT, padx=10)
                
                btn_skip = ttk.Button(sol2_frame, text="跳过此步骤", 
                                     command=lambda: self._apply_solution_b(wizard))
                btn_skip.pack(side=tk.RIGHT, padx=10)
        
        # 页面3：快速上手指南
        guide_page = ttk.Frame(notebook, padding=20)
        notebook.add(guide_page, text=" 📖 快速上手 ")
        
        ttk.Label(guide_page, text="📚 三步开始使用（超简单！）",
                 font=("Microsoft YaHei UI", 14, "bold")).pack(pady=(10, 20))
        
        steps = [
            ("第1步：打开摄像头", 
             "点击「打开摄像头」按钮 → 选择您的摄像头设备\n"
             "💡 提示：如果不知道选哪个，可以点「检测摄像头」"),
            ("第2步：拍照识别或采集样本", 
             "• 直接使用：点「拍照并识别」查看识别结果\n"
             "• 训练模式：先点「进入采集模式」，然后按空格键拍照"),
            ("第3步：（可选）训练自己的模型", 
             "如果识别效果不好，可以：\n"
             "① 点「新建训练任务」→ ② 采集样本 → ③ 点击「训练」\n"
             "训练完成后会自动加载新模型！"),
        ]
        
        for i, (title, desc) in enumerate(steps, 1):
            step_frame = ttk.LabelFrame(guide_page, text=title, padding=10)
            step_frame.pack(fill=tk.X, pady=8)
            ttk.Label(step_frame, text=desc, font=("Microsoft YaHei UI", 9),
                     justify="left").pack(anchor="w", padx=10)
        
        ttk.Separator(guide_page, orient="horizontal").pack(fill=tk.X, pady=15)
        
        shortcut_frame = ttk.LabelFrame(guide_page, text="⌨️ 常用快捷键", padding=10)
        shortcut_frame.pack(fill=tk.X)
        shortcuts_text = (
            "空格键 = 拍照    |    ESC = 关闭摄像头/退出采集    |    "
            "Ctrl+Enter = 进入/退出采集模式    |    "
            "📐 绘制识别区域 = 限定检测范围"
        )
        ttk.Label(shortcut_frame, text=shortcuts_text, font=("Consolas", 9)).pack()
        
        # 底部按钮
        btn_frame = ttk.Frame(wizard)
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=10)
        
        def close_wizard():
            wizard.destroy()
            # 标记已完成首次运行
            first_run_file = self.project_root / ".first_run_completed"
            first_run_file.write_text("completed", encoding="utf-8")
        
        ttk.Button(btn_frame, text=" 我知道了，开始使用 ", command=close_wizard,
                  style="Accent.TButton").pack(side=tk.RIGHT, padx=5)

    def _apply_solution_a(self, wizard):
        """应用方案A：使用预训练基础模型"""
        try:
            # 设置为使用预训练回退
            self.var_fallback.set(True)
            self.use_pretrained_fallback = True
            self.fallback = "yolov8n.pt"
            
            # 更新UI状态
            self.on_save_user_settings()
            
            messagebox.showinfo(
                "✅ 已启用基础模式",
                "已为您配置好基础预训练模型！\n\n"
                "现在您可以：\n"
                "✅ 打开摄像头进行预览\n"
                "✅ 使用「采集模式」收集训练数据\n"
                "✅ 训练完成后自动切换到自定义模型\n\n"
                "点击确定关闭向导，开始使用吧！"
            )
            wizard.destroy()
            
            # 标记首次运行完成
            first_run_file = self.project_root / ".first_run_completed"
            first_run_file.write_text("completed", encoding="utf-8")
            
        except Exception as e:
            messagebox.showerror("操作失败", f"抱歉，操作过程中出现错误：\n{str(e)}")

    def _apply_solution_b(self, wizard):
        """应用方案B：跳过"""
        messagebox.showinfo(
            "已跳过",
            "好的，您可以稍后自行配置模型。\n\n"
            "提示：在「模型与训练」标签页中可以管理模型设置。"
        )
        wizard.destroy()
        
        # 标记首次运行完成
        first_run_file = self.project_root / ".first_run_completed"
        first_run_file.write_text("completed", encoding="utf-8")

    def _build_ui(self) -> None:
        self.root.title("传送带视觉识别 — 可视化增强版 v2.0")
        self.root.minsize(1280, 800)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        outer = ttk.Frame(self.root, padding=6)
        outer.pack(fill=tk.BOTH, expand=True)

        nb = ttk.Notebook(outer)
        nb.pack(fill=tk.BOTH, expand=True)

        tab_cam = ttk.Frame(nb, padding=8)
        tab_train = ttk.Frame(nb, padding=8)
        tab_items = ttk.Frame(nb, padding=8)
        tab_samples = ttk.Frame(nb, padding=8)
        tab_industry = ttk.Frame(nb, padding=8)
        tab_help = ttk.Frame(nb, padding=8)

        nb.add(tab_cam, text="  📷 图像识别  ")
        nb.add(tab_train, text="  🎯 模型与训练  ")
        nb.add(tab_items, text="  📦 物品管理  ")
        nb.add(tab_samples, text="  🖼️ 样本浏览  ")
        nb.add(tab_industry, text="  🔌 工业通信  ")
        nb.add(tab_help, text="  ❓ 使用说明  ")

        self._build_tab_camera(tab_cam)
        self._build_tab_training(tab_train)
        self._build_tab_items(tab_items)
        self._build_tab_samples(tab_samples)
        self._build_tab_industry(tab_industry)
        self._build_tab_help(tab_help)
        self._build_status_bar(outer)

        self._init_item_picker()
        self.refresh_model_list()

    def _build_status_bar(self, parent):
        """底部状态栏"""
        status_bar = ttk.Frame(parent)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM, pady=(4, 0))

        self.cam_indicator = tk.Canvas(status_bar, width=16, height=16, highlightthickness=0)
        self.cam_indicator.pack(side=tk.LEFT, padx=(0, 4))
        self._draw_indicator(self.cam_indicator, "gray")

        self.status_label = ttk.Label(status_bar, text="就绪 | 就绪", width=50)
        self.status_label.pack(side=tk.LEFT, padx=4)

        self.fps_label = ttk.Label(status_bar, text="FPS: --")
        self.fps_label.pack(side=tk.RIGHT, padx=10)

        self.model_status_label = ttk.Label(status_bar, text="模型: 未加载")
        self.model_status_label.pack(side=tk.RIGHT, padx=10)

        self.collect_mode_label = ttk.Label(status_bar, text="", foreground="orange")
        self.collect_mode_label.pack(side=tk.RIGHT, padx=10)

    def _draw_indicator(self, canvas, color: str):
        canvas.delete("all")
        colors = {"green": "#00FF00", "red": "#FF0000", "gray": "#808080", "orange": "#FFA500"}
        canvas.create_oval(2, 2, 14, 14, fill=colors.get(color, color), outline="white")

    def _build_tab_camera(self, parent: ttk.Frame) -> None:
        # 使用水平PanedWindow实现左右布局
        main_area = ttk.PanedWindow(parent, orient=tk.HORIZONTAL)
        main_area.pack(fill=tk.BOTH, expand=True)

        # ========== 左侧：视频预览区 ==========
        left_frame = ttk.Frame(main_area)
        main_area.add(left_frame, weight=8)  # 增加权重到8，让视频区域占据大部分空间

        # 视频画面容器（居中显示，使用 Canvas 支持绘制 ROI）
        video_container = ttk.Frame(left_frame)
        video_container.pack(expand=True, fill=tk.BOTH, padx=(0, 8))

        self.video_canvas = tk.Canvas(
            video_container,
            bg="#1a1a2e",
            highlightthickness=1,
            highlightbackground="#333355",
        )
        self.video_canvas.pack(expand=True, fill=tk.BOTH)
        self.video_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.video_canvas.bind("<Motion>", self._on_canvas_motion)
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)

        # ROI 控制行
        roi_row = ttk.Frame(left_frame)
        roi_row.pack(fill=tk.X, pady=(4, 0))
        self.btn_roi_draw = ttk.Button(roi_row, text="📐 绘制识别区域", command=self._on_toggle_roi_mode)
        self.btn_roi_draw.pack(side=tk.LEFT, padx=4)
        self.btn_roi_clear = ttk.Button(roi_row, text="清除区域", command=self._on_clear_roi, state=tk.DISABLED)
        self.btn_roi_clear.pack(side=tk.LEFT, padx=4)
        
        # 坐标显示标签
        self.lbl_cursor_pos = ttk.Label(roi_row, text="坐标: (---, ---)", foreground="blue", width=18)
        self.lbl_cursor_pos.pack(side=tk.LEFT, padx=(8, 0))
        
        self.lbl_roi_info = ttk.Label(roi_row, text="未设置识别区域（全图识别）", foreground="gray")
        self.lbl_roi_info.pack(side=tk.LEFT, padx=(12, 0))

        # 控制按钮行
        cam_row = ttk.Frame(left_frame)
        cam_row.pack(fill=tk.X, pady=(8, 4))
        ttk.Label(cam_row, text="摄像头:").pack(side=tk.LEFT, padx=(0, 4))
        self.camera_var = tk.StringVar(value=str(self.camera.device_index))
        self.camera_combo = ttk.Combobox(cam_row, textvariable=self.camera_var, width=28, state="normal")
        self.camera_combo.pack(side=tk.LEFT, padx=4)
        self.btn_scan = ttk.Button(cam_row, text="检测摄像头", command=self.on_scan_cameras)
        self.btn_scan.pack(side=tk.LEFT, padx=4)

        bar = ttk.Frame(left_frame)
        bar.pack(fill=tk.X, pady=4)
        self.btn_open = ttk.Button(bar, text="打开摄像头", command=self.on_open_camera)
        self.btn_open.pack(side=tk.LEFT, padx=4)
        self.btn_snap = ttk.Button(bar, text="拍照并识别", command=self.on_capture, state=tk.DISABLED)
        self.btn_snap.pack(side=tk.LEFT, padx=4)
        self.btn_close = ttk.Button(bar, text="关闭摄像头", command=self.on_close_camera, state=tk.DISABLED)
        self.btn_close.pack(side=tk.LEFT, padx=4)
        self.btn_switch = ttk.Button(bar, text="切换到所选摄像头", command=self.on_switch_camera, state=tk.DISABLED)
        self.btn_switch.pack(side=tk.LEFT, padx=4)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=6, fill=tk.Y)
        self.btn_collect_mode = ttk.Button(bar, text="进入采集模式", command=self.on_toggle_collect_mode, state=tk.DISABLED, takefocus=False)
        self.btn_collect_mode.pack(side=tk.LEFT, padx=4)

        # 导入图片标注按钮（新增）
        self.btn_import_label = ttk.Button(bar, text="📁 导入图片标注", command=self.on_import_images_for_labeling, takefocus=False)
        self.btn_import_label.pack(side=tk.LEFT, padx=4)

        # ★ 关键：禁用工具栏按钮的焦点能力，防止空格键触发按钮
        self.btn_open.config(takefocus=False)
        self.btn_snap.config(takefocus=False)
        self.btn_close.config(takefocus=False)
        self.btn_switch.config(takefocus=False)

        self.collect_item_frame = ttk.Frame(bar)
        self.var_collect_item = tk.StringVar()
        self.cmb_collect_item = ttk.Combobox(self.collect_item_frame, textvariable=self.var_collect_item, width=24, state="readonly")
        self.cmb_collect_item.pack(side=tk.LEFT, padx=4)
        self.lbl_collect_hint = ttk.Label(self.collect_item_frame, text="(↑↓切换)", foreground="gray")
        self.lbl_collect_hint.pack(side=tk.LEFT)
        self.collect_item_frame.pack_forget()

        opt_frame = ttk.Frame(left_frame)
        opt_frame.pack(fill=tk.X, pady=(4, 0))

        left_opt = ttk.Frame(opt_frame)
        left_opt.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Checkbutton(left_opt, text="实时检测叠加", variable=self.var_realtime_detect).pack(side=tk.LEFT, padx=4)
        ttk.Label(left_opt, text="|").pack(side=tk.LEFT)
        
        # 实时识别模式按钮（启动/停止）
        self.btn_realtime_mode = ttk.Button(left_opt, text="▶ 启动实时识别", command=self._on_realtime_mode_toggle)
        self.btn_realtime_mode.pack(side=tk.LEFT, padx=4)

        # ★ 新增：连拍图像预览按钮
        self.btn_burst_preview = ttk.Button(left_opt, text="📷 查看连拍结果", command=self._show_burst_preview_window)
        self.btn_burst_preview.pack(side=tk.LEFT, padx=4)

        ttk.Label(left_opt, text="|").pack(side=tk.LEFT)
        
        ttk.Label(left_opt, text="当前模型:").pack(side=tk.LEFT, padx=(8, 4))
        self.var_active_model = tk.StringVar(value=self._model_path_display())
        ttk.Label(left_opt, textvariable=self.var_active_model, foreground="blue", width=32).pack(side=tk.LEFT, padx=4)

        right_opt = ttk.Frame(opt_frame)
        right_opt.pack(side=tk.RIGHT)

        ttk.Label(right_opt, text="快速切换:").pack(side=tk.LEFT, padx=(0, 4))
        self.cmb_models = ttk.Combobox(right_opt, textvariable=self.var_model_pick, width=35, state="readonly")
        self.cmb_models.pack(side=tk.LEFT, padx=4)
        ttk.Button(right_opt, text="切换", command=self.on_switch_model_quick, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Button(right_opt, text="🔄", command=self.refresh_model_list, width=3).pack(side=tk.LEFT, padx=2)

        # ========== 右侧：结果面板 ==========
        right_panel = ttk.Frame(main_area, width=280)  # 进一步减小到280px
        main_area.add(right_panel, weight=1)
        right_panel.pack_propagate(False)  # 固定右侧宽度，不允许扩展

        notebook_right = ttk.Notebook(right_panel)
        notebook_right.pack(fill=tk.BOTH, expand=True, padx=(4, 0))

        result_tab = ttk.Frame(notebook_right, padding=6)
        history_tab = ttk.Frame(notebook_right, padding=6)
        notebook_right.add(result_tab, text=" 📋 识别结果 ")
        notebook_right.add(history_tab, text=" 📜 历史记录 ")

        # 识别结果标签页
        self.result_var = tk.StringVar(value="等待识别...")
        result_display = ttk.LabelFrame(result_tab, text="最新检测结果", padding=10)
        result_display.pack(fill=tk.X, pady=(0, 6))

        result_text = ttk.Label(
            result_display,
            textvariable=self.result_var,
            font=("Microsoft YaHei UI", 10, "bold"),
            wraplength=250,  # 适应280px宽的面板
            justify="left"
        )
        result_text.pack(anchor="w", pady=(0, 8))

        detail_btn_frame = ttk.Frame(result_display)
        detail_btn_frame.pack(fill=tk.X)
        ttk.Button(detail_btn_frame, text="🔍 查看详情", command=self._show_detection_detail).pack(side=tk.LEFT, padx=2)
        ttk.Button(detail_btn_frame, text="📤 导出历史", command=self._export_history_csv).pack(side=tk.LEFT, padx=2)

        # 快速统计
        stats_frame = ttk.LabelFrame(result_tab, text="📊 今日统计", padding=8)
        stats_frame.pack(fill=tk.X, pady=(6, 0))

        self.stats_total_label = ttk.Label(stats_frame, text="总识别次数: 0", font=("Microsoft YaHei UI", 9))
        self.stats_total_label.pack(anchor="w")

        self.stats_success_label = ttk.Label(stats_frame, text="成功识别: 0", font=("Microsoft YaHei UI", 9), foreground="green")
        self.stats_success_label.pack(anchor="w")

        self.stats_empty_label = ttk.Label(stats_frame, text="空传送带: 0", font=("Microsoft YaHei UI", 9), foreground="gray")
        self.stats_empty_label.pack(anchor="w")

        self._build_history_panel(history_tab)

    def _build_history_panel(self, parent):
        """构建历史记录面板"""
        ctrl_frame = ttk.Frame(parent)
        ctrl_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ctrl_frame, text="📜 识别历史记录").pack(side=tk.LEFT)
        ttk.Button(ctrl_frame, text="导出CSV", command=self._export_history_csv).pack(side=tk.RIGHT, padx=2)
        ttk.Button(ctrl_frame, text="清空记录", command=self._clear_history).pack(side=tk.RIGHT, padx=2)

        columns = ("时间", "编号", "物品名称", "类别", "置信度", "结果")
        self.history_tree = ttk.Treeview(parent, columns=columns, show="headings", height=8)

        col_widths = {"时间": 100, "编号": 60, "物品名称": 100, "类别": 100, "置信度": 80, "结果": 150}
        for col in columns:
            self.history_tree.heading(col, text=col)
            self.history_tree.column(col, width=col_widths.get(col, 100), anchor="center")

        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)

        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.history_tree.bind("<Double-1>", lambda e: self._show_detection_detail())

    def _build_tab_training(self, parent: ttk.Frame) -> None:
        lf_model = ttk.LabelFrame(parent, text="模型与识别参数", padding=10)
        lf_model.pack(fill=tk.X, pady=(0, 8))

        self.var_model_path = tk.StringVar(value=self._model_path_display())
        row1 = ttk.Frame(lf_model)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="权重文件(.pt):").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_model_path).pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        ttk.Button(row1, text="浏览…", command=self.on_browse_model).pack(side=tk.LEFT)

        self.var_fallback = tk.BooleanVar(value=self.use_pretrained_fallback)
        ttk.Checkbutton(lf_model, text="无自定义模型时使用预训练联调", variable=self.var_fallback).pack(anchor=tk.W)

        row2 = ttk.Frame(lf_model)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="识别置信度:").pack(side=tk.LEFT)
        self.var_conf = tk.StringVar(value=str(float(self.app_cfg.get("inference", {}).get("conf_threshold", 0.35))))
        ttk.Entry(row2, textvariable=self.var_conf, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Label(row2, text="(0.05-0.95)").pack(side=tk.LEFT, padx=2)
        
        ttk.Label(row2, text="|").pack(side=tk.LEFT, padx=8)
        
        ttk.Label(row2, text="IoU阈值:").pack(side=tk.LEFT)
        self.var_iou = tk.StringVar(value=str(float(self.app_cfg.get("inference", {}).get("iou_threshold", 0.5))))
        ttk.Entry(row2, textvariable=self.var_iou, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Label(row2, text="(0.05-0.95)").pack(side=tk.LEFT, padx=2)
        
        ttk.Button(row2, text="应用模型设置", command=self.on_apply_model_settings).pack(side=tk.LEFT, padx=6)
        ttk.Button(row2, text="保存配置", command=self.on_save_user_settings).pack(side=tk.LEFT, padx=4)

        self.lbl_model_status = ttk.Label(lf_model, text=self._model_status_text())
        self.lbl_model_status.pack(anchor=tk.W)

        lf_task = ttk.LabelFrame(parent, text="训练模型（采集+标注+训练）", padding=10)
        lf_task.pack(fill=tk.BOTH, expand=True)

        task_row = ttk.Frame(lf_task)
        task_row.pack(fill=tk.X, pady=2)
        ttk.Button(task_row, text="新建训练任务", command=self.on_create_training_task).pack(side=tk.LEFT, padx=4)

        ttk.Separator(task_row, orient="vertical").pack(side=tk.LEFT, padx=8, fill=tk.Y)

        ttk.Label(task_row, text="选择任务:").pack(side=tk.LEFT, padx=(0, 4))
        self.var_train_task = tk.StringVar()
        self.cmb_train_task = ttk.Combobox(task_row, textvariable=self.var_train_task, width=32, state="readonly")
        self.cmb_train_task.pack(side=tk.LEFT, padx=4)
        self.cmb_train_task.bind("<<ComboboxSelected>>", self._on_train_task_changed)
        ttk.Button(task_row, text="🔄", command=self._refresh_train_task_list, width=3).pack(side=tk.LEFT, padx=2)

        self.var_task_name = tk.StringVar(value="未选择")
        self.lbl_task_detail = ttk.Label(task_row, textvariable=self.var_task_name, foreground="blue")
        self.lbl_task_detail.pack(side=tk.LEFT, padx=(8, 4))

        item_row = ttk.Frame(lf_task)
        item_row.pack(fill=tk.X, pady=4)
        ttk.Label(item_row, text="标注物品:").pack(side=tk.LEFT)
        self.var_item_pick = tk.StringVar()
        self.cmb_item_pick = ttk.Combobox(item_row, textvariable=self.var_item_pick, width=42, state="readonly")
        self.cmb_item_pick.pack(side=tk.LEFT, padx=6)
        ttk.Button(item_row, text="采集并标注一张", command=self.on_collect_and_label).pack(side=tk.LEFT, padx=4)
        self.var_sample_stat = tk.StringVar(value="样本数: train=0, val=0")
        ttk.Label(item_row, textvariable=self.var_sample_stat).pack(side=tk.LEFT, padx=8)

        btn_row = ttk.Frame(lf_task)
        btn_row.pack(fill=tk.X, pady=4)
        self.btn_gen_yaml = ttk.Button(btn_row, text="生成任务数据配置", command=self.on_generate_dataset_yaml)
        self.btn_gen_yaml.pack(side=tk.LEFT, padx=4)
        self.btn_train = ttk.Button(btn_row, text="训练当前任务模型", command=self.on_start_training)
        self.btn_train.pack(side=tk.LEFT, padx=4)
        self.btn_train_stop = ttk.Button(btn_row, text="停止训练", command=self.on_stop_training, state=tk.DISABLED)
        self.btn_train_stop.pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_row, text="打开任务输出目录", command=self.on_open_runs_folder).pack(side=tk.LEFT, padx=4)

        progress_frame = ttk.Frame(lf_task)
        progress_frame.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(progress_frame, text="训练进度:").pack(side=tk.LEFT)
        self.train_progress = ttk.Progressbar(progress_frame, mode="determinate", length=400)
        self.train_progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        self.train_progress_label = ttk.Label(progress_frame, text="")
        self.train_progress_label.pack(side=tk.LEFT, padx=4)

        log_frame = ttk.LabelFrame(lf_task, text="训练日志", padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.txt_train_log = scrolledtext.ScrolledText(log_frame, height=12, wrap=tk.WORD, font=("Consolas", 9))
        self.txt_train_log.pack(fill=tk.BOTH, expand=True)

    def _build_tab_items(self, parent: ttk.Frame) -> None:
        """构建物品管理标签页"""
        ctrl_frame = ttk.Frame(parent)
        ctrl_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(ctrl_frame, text="📦 物品类型管理", font=("Microsoft YaHei UI", 12, "bold")).pack(side=tk.LEFT)
        ttk.Button(ctrl_frame, text="➕ 添加物品", command=self._on_add_item).pack(side=tk.RIGHT, padx=4)
        ttk.Button(ctrl_frame, text="➖ 删除选中", command=self._on_delete_item).pack(side=tk.RIGHT, padx=4)
        ttk.Button(ctrl_frame, text="🔄 刷新列表", command=self._refresh_items_list).pack(side=tk.RIGHT, padx=4)

        columns = ("ID", "名称", "分类", "类别索引")
        self.items_tree = ttk.Treeview(parent, columns=columns, show="headings", height=15)

        for col in columns:
            self.items_tree.heading(col, text=col)
            self.items_tree.column(col, width=150 if col != "ID" else 60, anchor="center")

        items_scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.items_tree.yview)
        self.items_tree.configure(yscrollcommand=items_scrollbar.set)

        self.items_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        items_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._refresh_items_list()

        info_frame = ttk.LabelFrame(parent, text="说明", padding=8)
        info_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(info_frame, text="• 添加/删除物品后需重新训练模型才能生效\n• 类别索引 0 为系统保留（传送带无物品），不可修改或删除\n• 新增物品的类别索引从 1 开始递增\n• 🔒 标记的物品为系统保留项",
                 justify="left").pack(anchor="w")

    def _refresh_items_list(self):
        """刷新物品列表"""
        for item in self.items_tree.get_children():
            self.items_tree.delete(item)

        for item in self.catalog.all_items():
            tag = "reserved" if item.class_index == 0 else ""
            self.items_tree.insert("", "end", values=(
                item.id,
                item.name + (" 🔒" if item.class_index == 0 else ""),
                item.order_type,
                item.class_index
            ), tags=(tag,))

        self.items_tree.tag_configure("reserved", foreground="gray")

    def _on_add_item(self):
        """添加新物品"""
        dialog = tk.Toplevel(self.root)
        dialog.title("添加新物品")
        dialog.geometry("400x300")
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(dialog, text="物品ID:").grid(row=0, column=0, padx=10, pady=8, sticky="e")
        var_id = tk.StringVar()
        max_id = max((item.id for item in self.catalog.all_items()), default=0)
        var_id.set(str(max_id + 1))
        ttk.Entry(dialog, textvariable=var_id, width=30).grid(row=0, column=1, padx=10, pady=8)

        ttk.Label(dialog, text="物品名称:").grid(row=1, column=0, padx=10, pady=8, sticky="e")
        var_name = tk.StringVar()
        ttk.Entry(dialog, textvariable=var_name, width=30).grid(row=1, column=1, padx=10, pady=8)

        ttk.Label(dialog, text="分类:").grid(row=2, column=0, padx=10, pady=8, sticky="e")
        var_type = tk.StringVar()
        type_combo = ttk.Combobox(dialog, textvariable=var_type, width=27)
        type_combo["values"] = list(set(item.order_type for item in self.catalog.all_items())) or ["未分类"]
        type_combo.grid(row=2, column=1, padx=10, pady=8)

        ttk.Label(dialog, text="类别索引:").grid(row=3, column=0, padx=10, pady=8, sticky="e")
        var_class_idx = tk.StringVar()
        max_class = max((item.class_index for item in self.catalog.all_items() if item.class_index > 0), default=0)
        var_class_idx.set(str(max_class + 1))
        ttk.Entry(dialog, textvariable=var_class_idx, width=30).grid(row=3, column=1, padx=10, pady=8)

        def add():
            try:
                new_id = int(var_id.get().strip())
                new_name = var_name.get().strip()
                new_type = var_type.get().strip() or "未分类"
                new_class_idx = int(var_class_idx.get().strip())
            except ValueError:
                messagebox.showerror("错误", "请输入有效的数字ID和类别索引")
                return

            if not new_name:
                messagebox.showerror("错误", "请输入物品名称")
                return

            if new_class_idx == 0:
                messagebox.showerror("错误", "类别索引 0 为系统保留项（传送带无物品），不可使用！\n请使用 1 及以上的类别索引。")
                return

            existing_ids = [item.id for item in self.catalog.all_items()]
            if new_id in existing_ids:
                messagebox.showerror("错误", f"ID {new_id} 已存在")
                return

            existing_classes = [item.class_index for item in self.catalog.all_items()]
            if new_class_idx in existing_classes:
                messagebox.showerror("错误", f"类别索引 {new_class_idx} 已被使用")
                return

            self._add_item_to_config(new_id, new_name, new_type, new_class_idx)
            dialog.destroy()
            messagebox.showinfo("成功", f"已添加物品: {new_name}")

        btn_frame = ttk.Frame(dialog)
        btn_frame.grid(row=4, column=0, columnspan=2, pady=20)
        ttk.Button(btn_frame, text="添加", command=add).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_frame, text="取消", command=dialog.destroy).pack(side=tk.LEFT, padx=10)

    def _add_item_to_config(self, item_id: int, name: str, order_type: str, class_index: int):
        """将新物品添加到配置文件"""
        items_path = self.project_root / "config" / "items.yaml"
        data = yaml.safe_load(items_path.read_text(encoding="utf-8"))
        data["items"].append({
            "id": item_id,
            "name": name,
            "order_type": order_type,
            "class_index": class_index
        })
        items_path.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False), encoding="utf-8")
        self.catalog = ItemsCatalog.from_yaml_path(items_path)
        self._class_colors = self._generate_class_colors()
        self._refresh_items_list()
        self._init_item_picker()

    def _on_delete_item(self):
        """删除选中的物品"""
        selected = self.items_tree.selection()
        if not selected:
            messagebox.showwarning("提示", "请先选择要删除的物品")
            return

        item_values = self.items_tree.item(selected[0])["values"]
        item_id, item_name, item_order_type, item_class_idx = item_values

        if item_class_idx == 0:
            messagebox.showwarning("提示", "\"传送带无物品\"（类别索引0）为系统保留项，不可修改或删除！")
            return

        if not messagebox.askyesno("确认删除", f"确定要删除物品 \"{item_name}\" (ID={item_id}) 吗？\n\n⚠️ 删除后需重新训练模型！"):
            return

        items_path = self.project_root / "config" / "items.yaml"
        data = yaml.safe_load(items_path.read_text(encoding="utf-8"))
        data["items"] = [item for item in data["items"] if item["id"] != item_id]
        items_path.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False), encoding="utf-8")
        self.catalog = ItemsCatalog.from_yaml_path(items_path)
        self._class_colors = self._generate_class_colors()
        self._refresh_items_list()
        self._init_item_picker()
        messagebox.showinfo("成功", f"已删除物品: {item_name}")

    def _build_tab_samples(self, parent: ttk.Frame) -> None:
        """构建样本数据浏览标签页"""
        ctrl_frame = ttk.Frame(parent)
        ctrl_frame.pack(fill=tk.X, pady=(0, 8))

        row1 = ttk.Frame(ctrl_frame)
        row1.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(row1, text="🖼️ 训练样本预览", font=("Microsoft YaHei UI", 12, "bold")).pack(side=tk.LEFT)

        ttk.Label(row1, text="训练任务:").pack(side=tk.LEFT, padx=(20, 4))
        self.var_sample_task = tk.StringVar()
        self.cmb_sample_task = ttk.Combobox(row1, textvariable=self.var_sample_task, width=28, state="readonly")
        self.cmb_sample_task.pack(side=tk.LEFT, padx=4)
        self.cmb_sample_task.bind("<<ComboboxSelected>>", self._on_sample_task_changed)

        ttk.Label(row1, text="筛选类别:").pack(side=tk.LEFT, padx=(16, 4))
        self.sample_filter = ttk.Combobox(row1, width=20, state="readonly")
        self.sample_filter.pack(side=tk.LEFT, padx=4)
        ttk.Button(row1, text="刷新", command=self._refresh_sample_browser).pack(side=tk.LEFT, padx=4)

        row2 = ttk.Frame(ctrl_frame)
        row2.pack(fill=tk.X)

        ttk.Separator(row2, orient="vertical").pack(side=tk.LEFT, padx=8, fill=tk.Y)

        self.var_select_all = tk.BooleanVar(value=False)
        ttk.Checkbutton(row2, text="全选", variable=self.var_select_all, command=self._toggle_select_all_samples).pack(side=tk.LEFT, padx=4)

        ttk.Button(row2, text="🗑️ 删除选中", command=self._delete_selected_samples).pack(side=tk.LEFT, padx=4)

        self.selected_count_label = ttk.Label(row2, text="已选择: 0 张")
        self.selected_count_label.pack(side=tk.LEFT, padx=(8, 4))

        ttk.Label(row2, text="|").pack(side=tk.LEFT, padx=4)
        self.sample_info_label = ttk.Label(row2, text="共 0 张图片")
        self.sample_info_label.pack(side=tk.LEFT, padx=4)

        canvas_container = ttk.Frame(parent)
        canvas_container.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(canvas_container, highlightthickness=0, bd=0)
        sample_scrollbar = ttk.Scrollbar(canvas_container, orient="vertical", command=canvas.yview)
        h_scrollbar = ttk.Scrollbar(canvas_container, orient="horizontal", command=canvas.xview)
        self.sample_grid = ttk.Frame(canvas)

        canvas.configure(yscrollcommand=sample_scrollbar.set, xscrollcommand=h_scrollbar.set)
        sample_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas_window_id = canvas.create_window((0, 0), window=self.sample_grid, anchor="nw")

        def on_canvas_configure(event):
            w = max(event.width, 1)
            canvas.itemconfig(self.canvas_window_id, width=w)
            canvas.update_idletasks()
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_frame_configure(event):
            canvas.update_idletasks()
            bbox = canvas.bbox("all")
            if bbox:
                canvas.configure(scrollregion=bbox)

        canvas.bind("<Configure>", on_canvas_configure)
        self.sample_grid.bind("<Configure>", on_frame_configure)

        self.canvas = canvas
        self.selected_samples: set = set()

        self._refresh_task_list_for_samples()
        self._refresh_train_task_list()

    def _refresh_train_task_list(self):
        """刷新训练标签页的任务下拉列表"""
        tasks_dir = self.project_root / "training_tasks"
        if not tasks_dir.exists():
            if hasattr(self, 'cmb_train_task'):
                self.cmb_train_task["values"] = []
            return

        task_folders = sorted(
            [d for d in tasks_dir.iterdir() if d.is_dir() and d.name.startswith("task_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        print(f"[DEBUG] 找到 {len(task_folders)} 个训练任务:")
        for tf in task_folders:
            print(f"  - {tf.name}")

        task_display = []
        for tf in task_folders:
            ds = tf / "dataset"
            train_dir = ds / "images" / "train" if ds.exists() else None
            val_dir = ds / "images" / "val" if ds.exists() else None
            n_train = len(list(train_dir.glob("*.jpg"))) + len(list(train_dir.glob("*.png"))) if train_dir else 0
            n_val = len(list(val_dir.glob("*.jpg"))) + len(list(val_dir.glob("*.png"))) if val_dir else 0
            total = n_train + n_val
            # 解析任务名称：task_YYYYmmdd_HHMMSS -> YYYYmmddHHMMSS
            time_part = tf.name.replace("task_", "")
            # 去掉中间的下划线，得到纯数字时间戳
            time_str = time_part.replace("_", "")
            # 确保至少有14个字符（YYYYmmddHHMMSS）
            if len(time_str) >= 14:
                display_name = f"{time_str[:4]}-{time_str[4:6]}-{time_str[6:8]} {time_str[8:10]}:{time_str[10:12]} ({total}张)"
            else:
                display_name = f"{tf.name} ({total}张)"
            print(f"[DEBUG] 任务: {tf.name} -> 显示: {display_name}")
            task_display.append((tf, display_name, n_train, n_val))

        values = [d[1] for d in task_display]
        if hasattr(self, 'cmb_train_task'):
            self.cmb_train_task["values"] = values
            print(f"[DEBUG] 设置下拉框值: {len(values)} 个")
        self._train_task_map = {d[1]: (d[0], d[2], d[3]) for d in task_display}

        if values:
            best_match = None
            current_ds_path = str(self.current_task_dataset_root) if self.current_task_dataset_root else ""
            for tf, dn, nt, nv in task_display:
                if str(tf / "dataset") == current_ds_path:
                    best_match = dn
                    break
            if best_match and best_match in values:
                self.var_train_task.set(best_match)
            elif values:
                self.var_train_task.set(values[0])
            self._on_train_task_changed()
        else:
            self.var_task_name.set("无历史任务")
            self.var_sample_stat.set(value="样本数: train=0, val=0")

    def _on_train_task_changed(self, event=None):
        """训练任务下拉框切换事件"""
        selected = self.var_train_task.get()
        if selected and selected in getattr(self, '_train_task_map', {}):
            task_path, n_train, n_val = self._train_task_map[selected]
            ds = task_path / "dataset"
            if ds.exists():
                self.current_task_dir = task_path
                self.current_task_dataset_root = ds
                self.var_task_name.set(f"✅ train={n_train}, val={n_val}")
                self.var_sample_stat.set(value=f"样本数: train={n_train}, val={n_val}")
                self.txt_train_log.insert(tk.END, f"\n—— 已切换到任务: {task_path.name} ——\n")
                self.txt_train_log.see(tk.END)
                self._set_sample_stat()
                self._refresh_sample_browser()
                if n_train > 0 or n_val > 0:
                    self.btn_gen_yaml.config(state=tk.NORMAL)
                else:
                    self.btn_gen_yaml.config(state=tk.DISABLED)
                return

        self.var_task_name.set("未选择有效任务")
        self.var_sample_stat.set(value="样本数: train=0, val=0")

    def _refresh_task_list_for_samples(self):
        """刷新样本预览的训练任务下拉列表"""
        tasks_dir = self.project_root / "training_tasks"
        if not tasks_dir.exists():
            self.cmb_sample_task["values"] = []
            return

        task_folders = sorted(
            [d for d in tasks_dir.iterdir() if d.is_dir() and d.name.startswith("task_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        task_display = []
        for tf in task_folders:
            ds = tf / "dataset"
            train_dir = ds / "images" / "train" if ds.exists() else None
            val_dir = ds / "images" / "val" if ds.exists() else None
            n_train = len(list(train_dir.glob("*.jpg"))) if train_dir else 0
            n_val = len(list(val_dir.glob("*.jpg"))) if val_dir else 0
            total = n_train + n_val
            time_str = tf.name.replace("task_", "")[:12]
            display_name = f"{time_str[:4]}-{time_str[4:6]}-{time_str[6:8]} {time_str[8:10]}:{time_str[10:12]} ({total}张)"
            task_display.append((tf, display_name))

        values = [d[1] for d in task_display]
        self.cmb_sample_task["values"] = values
        self._sample_task_map = {d[1]: d[0] for d in task_display}

        if values:
            current_ds_path = str(self.current_task_dataset_root) if self.current_task_dataset_root else ""
            best_match = None
            for tf, dn in task_display:
                if str(tf / "dataset") == current_ds_path:
                    best_match = dn
                    break
            if best_match and best_match in values:
                self.var_sample_task.set(best_match)
            else:
                self.var_sample_task.set(values[0])
            self._on_sample_task_changed()
        else:
            self.sample_info_label.config(text="无训练任务")

    def _on_sample_task_changed(self, event=None):
        """样本预览中切换训练任务"""
        selected = self.var_sample_task.get()
        if selected and selected in getattr(self, '_sample_task_map', {}):
            task_path = self._sample_task_map[selected]
            ds = task_path / "dataset"
            if ds.exists():
                self._sample_browse_dataset_root = ds
                self._refresh_sample_browser()
                return
        self._sample_browse_dataset_root = None
        self._refresh_sample_browser()

    def _refresh_sample_browser(self):
        """刷新样本缩略图网格"""
        for widget in self.sample_grid.winfo_children():
            widget.destroy()

        self.selected_samples.clear()
        self._update_selected_count()

        ds = getattr(self, '_sample_browse_dataset_root', None) or self.current_task_dataset_root
        if not ds or not ds.exists():
            self.sample_info_label.config(text="请先创建或选择训练任务")
            return

        train_dir = ds / "images" / "train"
        val_dir = ds / "images" / "val"

        images = []
        if train_dir.exists():
            images.extend(sorted(train_dir.glob("*.jpg")))
            images.extend(sorted(train_dir.glob("*.png")))
        if val_dir.exists():
            images.extend(sorted(val_dir.glob("*.jpg")))
            images.extend(sorted(val_dir.glob("*.png")))

        if not images:
            self.sample_info_label.config(text="暂无样本数据")
            return

        filter_val = self.sample_filter.get()
        if filter_val and filter_val != "全部":
            try:
                target_class = int(filter_val.split("|")[0].strip())
                label_dir_train = ds / "labels" / "train"
                label_dir_val = ds / "labels" / "val"
                filtered_images = []
                for img_path in images:
                    is_val = "val" in str(img_path)
                    lbl_dir = label_dir_val if is_val else label_dir_train
                    lbl_path = lbl_dir / (img_path.stem + ".txt")
                    if lbl_path.exists():
                        content = lbl_path.read_text(encoding="utf-8").strip()
                        if content:
                            first_class = int(content.split()[0])
                            if first_class == target_class:
                                filtered_images.append(img_path)
                images = filtered_images
            except Exception:
                pass

        total = len(images)
        self.sample_info_label.config(text=f"共 {total} 张图片")

        for i, img_path in enumerate(images):
            row = i // 5
            col = i % 5

            card = ttk.Frame(self.sample_grid, padding=3, relief="groove")
            card.grid(row=row, column=col, padx=4, pady=4)

            path_str = str(img_path)

            try:
                photo = self._load_thumbnail(img_path)
                if photo is None:
                    raise RuntimeError("thumbnail load failed")

                img_frame = ttk.Frame(card)
                img_frame.pack()

                lbl = ttk.Label(img_frame, image=photo)
                lbl.image = photo
                lbl.pack()

                def on_click(e, p=img_path, frame=card, label_widget=lbl):
                    self._toggle_sample_selection(p, frame, label_widget)

                def on_right_click(e, p=img_path):
                    self._show_sample_context_menu(e, p)

                lbl.bind("<Button-1>", on_click)
                lbl.bind("<Button-3>", on_right_click)

                select_indicator = tk.Label(card, text="☐", font=("Segoe UI Symbol", 12), fg="gray", bg="#f0f0f0")
                select_indicator.place(relx=1.0, rely=0.0, anchor="ne", padx=-2, pady=-2)
                card.select_indicator = select_indicator
                card.img_path = img_path
            except Exception:
                pass

            is_val = "val" in str(img_path)
            prefix = "🔵" if is_val else "🟢"
            name = img_path.stem[:14]
            name_lbl = ttk.Label(card, text=f"{prefix} {name}", font=("Consolas", 8))
            name_lbl.pack()

    def _show_sample_detail(self, img_path: Path):
        """显示样本详情"""
        detail_win = tk.Toplevel(self.root)
        detail_win.title(f"样本详情 - {img_path.name}")
        detail_win.geometry("700x550")

        img = Image.open(img_path)
        img.thumbnail((650, 480))
        photo = ImageTk.PhotoImage(img)

        ttk.Label(detail_win, image=photo).pack(padx=10, pady=10)
        detail_win.image = photo

        info_frame = ttk.Frame(detail_win)
        info_frame.pack(fill=tk.X, padx=10, pady=5)

        lbl_path = img_path.parent.parent.parent / "labels" / "train" / (img_path.stem + ".txt")
        if lbl_path.exists():
            content = lbl_path.read_text(encoding="utf-8").strip()
            parts = content.split()
            if len(parts) >= 5:
                class_idx = int(parts[0])
                item = self.catalog.resolve(class_idx)
                item_name = item.name if item else f"未知类别({class_idx})"
                ttk.Label(info_frame, text=f"标注: 类别={class_idx}, 物品={item_name}", foreground="blue").pack(side=tk.LEFT)
        else:
            ttk.Label(info_frame, text="无标注文件", foreground="gray").pack(side=tk.LEFT)

        ttk.Button(detail_win, text="关闭", command=detail_win.destroy).pack(side=tk.LEFT, padx=5, pady=10)
        ttk.Button(detail_win, text="🗑️ 删除此样本", command=lambda: self._delete_single_sample(img_path, detail_win)).pack(side=tk.LEFT, padx=5, pady=10)

    def _toggle_sample_selection(self, img_path: Path, card_frame, label_widget):
        """切换样本选中状态"""
        path_str = str(img_path)
        
        if path_str in self.selected_samples:
            self.selected_samples.discard(path_str)
            card_frame.config(relief="groove")
            if hasattr(card_frame, 'select_indicator'):
                card_frame.select_indicator.config(text="☐", fg="gray")
            try:
                import tkinter as tk
                from PIL import Image, ImageTk
                img = Image.open(img_path)
                img.thumbnail((140, 105))
                photo = ImageTk.PhotoImage(img)
                label_widget.config(image=photo)
                label_widget.image = photo
            except Exception:
                pass
        else:
            self.selected_samples.add(path_str)
            card_frame.config(relief="solid")
            if hasattr(card_frame, 'select_indicator'):
                card_frame.select_indicator.config(text="☑", fg="red")
            try:
                from PIL import Image, ImageTk, ImageDraw
                img = Image.open(img_path)
                img.thumbnail((140, 105))
                overlay = Image.new('RGBA', img.size, (255, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                draw.rectangle([0, 0, img.size[0], img.size[1]], outline=(255, 0, 0), width=3)
                img = img.convert('RGBA')
                img = Image.alpha_composite(img, overlay)
                photo = ImageTk.PhotoImage(img.convert('RGB'))
                label_widget.config(image=photo)
                label_widget.image = photo
            except Exception:
                pass
        
        self._update_selected_count()

    def _update_selected_count(self):
        """更新选中计数显示"""
        count = len(self.selected_samples)
        self.selected_count_label.config(text=f"已选择: {count} 张")

    def _toggle_select_all_samples(self):
        """全选/取消全选"""
        if self.var_select_all.get():
            for child in self.sample_grid.winfo_children():
                if hasattr(child, 'img_path'):
                    path_str = str(child.img_path)
                    if path_str not in self.selected_samples:
                        self.selected_samples.add(path_str)
                        child.config(relief="solid")
                        if hasattr(child, 'select_indicator'):
                            child.select_indicator.config(text="☑", fg="red")
        else:
            self.selected_samples.clear()
            for child in self.sample_grid.winfo_children():
                if hasattr(child, 'img_path'):
                    child.config(relief="groove")
                    if hasattr(child, 'select_indicator'):
                        child.select_indicator.config(text="☐", fg="gray")
            
            for child in self.sample_grid.winfo_children():
                if hasattr(child, 'img_path') and hasattr(child, 'winfo_children'):
                    for widget in child.winfo_children():
                        if isinstance(widget, ttk.Frame):
                            for label in widget.winfo_children():
                                if isinstance(label, ttk.Label) and hasattr(label, 'image'):
                                    try:
                                        from PIL import Image, ImageTk
                                        img = Image.open(child.img_path)
                                        img.thumbnail((140, 105))
                                        photo = ImageTk.PhotoImage(img)
                                        label.config(image=photo)
                                        label.image = photo
                                    except:
                                        pass
        
        self._update_selected_count()

    def _show_sample_context_menu(self, event, img_path: Path):
        """右键菜单"""
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="查看详情", command=lambda: self._show_sample_detail(img_path))
        menu.add_separator()
        menu.add_command(label="删除此样本", command=lambda: self._delete_single_sample(img_path))
        menu.tk_popup(event.x_root, event.y_root)

    def _delete_selected_samples(self):
        """删除选中的所有样本"""
        if not self.selected_samples:
            messagebox.showwarning("提示", "请先选择要删除的样本（点击缩略图选中）")
            return

        count = len(self.selected_samples)
        if not messagebox.askyesno("确认删除", f"确定要删除选中的 {count} 个样本吗？\n\n⚠️ 这将同时删除对应的图片和标注文件！"):
            return

        deleted_count = 0
        failed_files = []
        
        for path_str in list(self.selected_samples):
            try:
                img_path = Path(path_str)
                
                if img_path.exists():
                    img_path.unlink()
                    deleted_count += 1
                
                lbl_path = img_path.parent.parent.parent / "labels" / "train" / (img_path.stem + ".txt")
                if lbl_path.exists():
                    lbl_path.unlink()
                    
                val_img_path = img_path.parent.parent / "val" / img_path.name
                if val_img_path.exists():
                    val_img_path.unlink()
                    val_lbl_path = img_path.parent.parent / "val" / (img_path.stem + ".txt")
                    if val_lbl_path.exists():
                        val_lbl_path.unlink()
                        
            except Exception as e:
                failed_files.append(str(img_path.name))

        self.selected_samples.clear()
        self.var_select_all.set(False)
        self._refresh_sample_browser()
        self._set_sample_stat()

        msg = f"成功删除 {deleted_count} 个样本"
        if failed_files:
            msg += f"\n\n失败 {len(failed_files)} 个:\n" + "\n".join(failed_files[:5])
            if len(failed_files) > 5:
                msg += f"\n... 等共 {len(failed_files)} 个"
        
        messagebox.showinfo("删除完成", msg)

    def _delete_single_sample(self, img_path: Path, detail_win=None):
        """删除单个样本"""
        item_name = img_path.stem
        
        if not messagebox.askyesno("确认删除", f"确定要删除样本 \"{item_name}\" 吗？\n\n将同时删除图片和标注文件"):
            return

        try:
            if img_path.exists():
                img_path.unlink()
            
            lbl_path = img_path.parent.parent.parent / "labels" / "train" / (img_path.stem + ".txt")
            if lbl_path.exists():
                lbl_path.unlink()
                
            val_img_path = img_path.parent.parent / "val" / img_path.name
            if val_img_path.exists():
                val_img_path.unlink()
                val_lbl_path = img_path.parent.parent / "val" / (img_path.stem + ".txt")
                if val_lbl_path.exists():
                    val_lbl_path.unlink()

            if detail_win:
                detail_win.destroy()
            
            self._refresh_sample_browser()
            self._set_sample_stat()
            
            messagebox.showinfo("成功", f"已删除样本: {item_name}")
            
        except Exception as e:
            messagebox.showerror("删除失败", f"无法删除 {item_name}:\n{str(e)}")

    def _build_tab_industry(self, parent: ttk.Frame) -> None:
        """Build the industrial communication tab (Modbus + Web API)."""
        from datetime import datetime as _dt

        lf_modbus = ttk.LabelFrame(parent, text="Modbus TCP 通信（FANUC机器人）", padding=12)
        lf_modbus.pack(fill=tk.X, pady=(0, 12))

        row1 = ttk.Frame(lf_modbus)
        row1.pack(fill=tk.X, pady=(0, 8))

        self.var_modbus_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(row1, text="启用 Modbus 通讯（主站模式）", variable=self.var_modbus_enabled,
                          command=self._on_modbus_toggle).pack(side=tk.LEFT)

        self.lbl_modbus_status = ttk.Label(row1, text="[未启动]", foreground="gray")
        self.lbl_modbus_status.pack(side=tk.LEFT, padx=(12, 0))

        row2 = ttk.Frame(lf_modbus)
        row2.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(row2, text="地址:").pack(side=tk.LEFT)
        
        # 从配置文件加载上次保存的Modbus地址（如果有）
        default_host = "0.0.0.0"
        try:
            user_settings_path = self.project_root / "config" / "user_settings.yaml"
            if user_settings_path.exists():
                import yaml as _yaml
                settings = _yaml.safe_load(user_settings_path.read_text(encoding="utf-8")) or {}
                modbus_cfg = settings.get("modbus", {})
                if isinstance(modbus_cfg, dict) and "host" in modbus_cfg:
                    default_host = str(modbus_cfg["host"])
        except Exception:
            pass
        
        self.var_mb_host = tk.StringVar(value=default_host)
        ttk.Entry(row2, textvariable=self.var_mb_host, width=14).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(row2, text="端口:").pack(side=tk.LEFT)
        
        # 从配置文件加载上次保存的Modbus端口（如果有）
        default_port = "502"
        try:
            user_settings_path = self.project_root / "config" / "user_settings.yaml"
            if user_settings_path.exists():
                import yaml as _yaml
                settings = _yaml.safe_load(user_settings_path.read_text(encoding="utf-8")) or {}
                modbus_cfg = settings.get("modbus", {})
                if isinstance(modbus_cfg, dict) and "port" in modbus_cfg:
                    default_port = str(int(modbus_cfg["port"]))
        except Exception:
            pass
        
        self.var_mb_port = tk.StringVar(value=default_port)
        ttk.Entry(row2, textvariable=self.var_mb_port, width=6).pack(side=tk.LEFT, padx=4)

        addr_info = ttk.LabelFrame(lf_modbus, text="Modbus 寄存器地址映射", padding=8)
        addr_info.pack(fill=tk.X, pady=(6, 0))

        addr_text = (
            "寄存器 40701  （机器人写入）= 触发拍照识别\n"
            "寄存器 40721  （PC写入，机器人读取）= 物品编号\n"
            "寄存器 40722  （PC写入，机器人读取）= 状态码\n"
            "\n"
            "状态码说明:\n"
            "  0 = 识别成功\n"
            "  1 = 传送带无物品\n"
            "  2 = 程序错误"
        )
        ttk.Label(addr_info, text=addr_text, font=("Consolas", 9), justify=tk.LEFT).pack(anchor=tk.W)

        mb_result_frame = ttk.LabelFrame(lf_modbus, text="最近一次 Modbus 返回结果", padding=8)
        mb_result_frame.pack(fill=tk.X, pady=(6, 0))
        self.lbl_mb_result = ttk.Label(mb_result_frame, text="暂无数据", font=("Consolas", 9), foreground="gray")
        self.lbl_mb_result.pack(anchor=tk.W)

        lf_web = ttk.LabelFrame(parent, text="Web API / MES 系统对接", padding=12)
        lf_web.pack(fill=tk.X, pady=(0, 12))

        wrow1 = ttk.Frame(lf_web)
        wrow1.pack(fill=tk.X, pady=(0, 8))

        self.var_webapi_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(wrow1, text="启用 Web API 服务", variable=self.var_webapi_enabled,
                          command=self._on_webapi_toggle).pack(side=tk.LEFT)

        self.lbl_web_status = ttk.Label(wrow1, text="[未启动]", foreground="gray")
        self.lbl_web_status.pack(side=tk.LEFT, padx=(12, 0))

        wrow2 = ttk.Frame(lf_web)
        wrow2.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(wrow2, text="地址:").pack(side=tk.LEFT)
        self.var_web_host = tk.StringVar(value="0.0.0.0")
        ttk.Entry(wrow2, textvariable=self.var_web_host, width=14).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(wrow2, text="端口:").pack(side=tk.LEFT)
        self.var_web_port = tk.StringVar(value="8080")
        ttk.Entry(wrow2, textvariable=self.var_web_port, width=6).pack(side=tk.LEFT, padx=4)

        url_row = ttk.Frame(lf_web)
        url_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(url_row, text="访问地址:", foreground="gray").pack(side=tk.LEFT)
        self.lbl_web_url = ttk.Label(url_row, text="--", foreground="#2563eb", cursor="hand2")
        self.lbl_web_url.pack(side=tk.LEFT, padx=6)
        self.lbl_web_url.bind("<Button-1>", lambda e: self._open_url())

        api_info = ttk.LabelFrame(lf_web, text="API 接口列表", padding=8)
        api_info.pack(fill=tk.X, pady=(6, 0))

        api_text = (
            "GET  /api/status     - 获取系统状态\n"
            "GET  /api/result     - 获取最新识别结果\n"
            "POST /api/trigger    - 触发拍照识别\n"
            "GET  /api/items      - 获取物品配置列表\n"
            "GET  /api/history    - 获取识别历史记录\n"
            "WS   /ws             - 实时事件推送"
        )
        ttk.Label(api_info, text=api_text, font=("Consolas", 9), justify=tk.LEFT).pack(anchor=tk.W)

        embed_note = ttk.LabelFrame(lf_web, text="MES 系统嵌入", padding=8)
        embed_note.pack(fill=tk.X, pady=(6, 0))
        embed_text = ("在 MES 系统中嵌入相机界面:\n"
                      "<iframe src='http://<IP>:8080/embed' \n"
                      "        width='100%' height='500'></iframe>")
        ttk.Label(embed_note, text=embed_text, font=("Consolas", 9), justify=tk.LEFT, foreground="gray").pack(anchor=tk.W)

        btn_row = ttk.Frame(parent)
        btn_row.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(btn_row, text="启动所有服务", command=self._on_start_all_services).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_row, text="停止所有服务", command=self._on_stop_all_services).pack(side=tk.LEFT, padx=4)

        log_lf = ttk.LabelFrame(parent, text="通信日志", padding=10)
        log_lf.pack(fill=tk.BOTH, expand=True)
        self.txt_industry_log = tk.Text(log_lf, height=10, wrap=tk.WORD, font=("Consolas", 9),
                                        bg="#1e293b", fg="#e2e8f0", state=tk.DISABLED)
        self.txt_industry_log.pack(fill=tk.BOTH, expand=True)
        ind_scrollbar = ttk.Scrollbar(log_lf, command=self.txt_industry_log.yview)
        ind_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_industry_log.config(yscrollcommand=ind_scrollbar.set)

    def _log_industry(self, msg: str) -> None:
        """Append message to industry tab log."""
        from datetime import datetime as _dt
        ts = _dt.now().strftime("%H:%M:%S")
        self.txt_industry_log.config(state=tk.NORMAL)
        self.txt_industry_log.insert(tk.END, f"[{ts}] {msg}\n")
        self.txt_industry_log.see(tk.END)
        self.txt_industry_log.config(state=tk.DISABLED)

    def _on_modbus_toggle(self) -> None:
        if self.var_modbus_enabled.get():
            self._start_modbus()
        else:
            self._stop_modbus()

    def _on_webapi_toggle(self) -> None:
        if self.var_webapi_enabled.get():
            self._start_web_api()
        else:
            self._stop_web_api()

    def _start_modbus(self) -> None:
        try:
            from src.modbus_server import create_modbus_server
            self._modbus_server = create_modbus_server({
                "host": self.var_mb_host.get(),
                "port": int(self.var_mb_port.get()),
            })
            self._modbus_server.on_trigger(self._handle_modbus_trigger)
            self._modbus_server.set_log_callback(self._log_industry)
            # 注册断连回调，用于显示弹窗提醒
            self._modbus_server.set_disconnect_callback(self._on_modbus_disconnected)
            ok = self._modbus_server.start()
            if ok:
                self.lbl_modbus_status.config(text=f"[运行中] {self.var_mb_host.get()}:{self.var_mb_port.get()}", foreground="green")
                self._log_industry(f"Modbus 主站已连接从站: {self.var_mb_host.get()}:{self.var_mb_port.get()}")
                self.update_status_to_apis(modbus_running=True)
            else:
                reason = getattr(self._modbus_server, '_last_error', '未知错误')
                self.var_modbus_enabled.set(False)
                self.lbl_modbus_status.config(text="[启动失败]", foreground="red")
                self._log_industry(f"Modbus 启动失败: {reason}（提示: pip install pymodbus）")
        except Exception as e:
            self.var_modbus_enabled.set(False)
            self.lbl_modbus_status.config(text="[错误]", foreground="red")
            self._log_industry(f"Modbus 错误: {e}")

    def _on_modbus_disconnected(self, disconnect_info) -> None:
        """Modbus连接断开时的回调，显示弹窗提醒"""
        from src.modbus_server import DisconnectionInfo

        if not isinstance(disconnect_info, DisconnectionInfo):
            return

        # 使用after()确保在主线程中显示弹窗
        self.root.after(0, lambda: self._show_modbus_disconnect_dialog(disconnect_info))

    def _show_modbus_disconnect_dialog(self, disconnect_info) -> None:
        """显示Modbus断连弹窗"""
        try:
            import tkinter.messagebox as messagebox

            time_str = disconnect_info.time.strftime("%H:%M:%S")

            # 更新状态标签
            self.lbl_modbus_status.config(
                text=f"[已断开] {time_str}",
                foreground="red"
            )

            # 显示警告弹窗
            dialog = tk.Toplevel(self.root)
            dialog.title("⚠️ Modbus连接断开")
            dialog.geometry("500x300")
            dialog.resizable(False, False)

            # 设置为模态对话框，置顶显示
            dialog.transient(self.root)
            dialog.grab_set()

            # 居中显示
            dialog.update_idletasks()
            width = dialog.winfo_width()
            height = dialog.winfo_height()
            x = (dialog.winfo_screenwidth() // 2) - (width // 2)
            y = (dialog.winfo_screenheight() // 2) - (height // 2)
            dialog.geometry(f"+{x}+{y}")

            # 主框架
            main_frame = ttk.Frame(dialog, padding=20)
            main_frame.pack(fill=tk.BOTH, expand=True)

            # 警告图标和标题
            title_frame = ttk.Frame(main_frame)
            title_frame.pack(fill=tk.X, pady=(0, 15))

            warning_label = ttk.Label(
                title_frame,
                text="⚠️ 连接断开",
                font=("Microsoft YaHei UI", 16, "bold"),
                foreground="red"
            )
            warning_label.pack(side=tk.LEFT)

            # 分隔线
            ttk.Separator(main_frame, orient="horizontal").pack(fill=tk.X, pady=10)

            # 信息内容
            info_frame = ttk.LabelFrame(main_frame, text="断连详情", padding=10)
            info_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))

            # 断开时间
            time_row = ttk.Frame(info_frame)
            time_row.pack(fill=tk.X, pady=5)
            ttk.Label(time_row, text="断连时间:", font=("Microsoft YaHei UI", 10, "bold")).pack(side=tk.LEFT)
            ttk.Label(time_row, text=time_str, foreground="blue").pack(side=tk.LEFT, padx=(10, 0))

            # 错误类型
            type_row = ttk.Frame(info_frame)
            type_row.pack(fill=tk.X, pady=5)
            ttk.Label(type_row, text="错误类型:", font=("Microsoft YaHei UI", 10, "bold")).pack(side=tk.LEFT)
            ttk.Label(type_row, text=disconnect_info.error_type, foreground="red").pack(side=tk.LEFT, padx=(10, 0))

            # 错误信息（可滚动）
            msg_label = ttk.Label(info_frame, text="错误信息:", font=("Microsoft YaHei UI", 10, "bold"))
            msg_label.pack(anchor=tk.W, pady=(5, 0))

            msg_text = tk.Text(info_frame, height=4, wrap=tk.WORD, font=("Consolas", 9))
            msg_text.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
            msg_text.insert("1.0", disconnect_info.error_msg)
            msg_text.config(state=tk.DISABLED)

            # 建议操作
            suggest_frame = ttk.LabelFrame(main_frame, text="建议操作", padding=10)
            suggest_frame.pack(fill=tk.X, pady=(0, 15))

            suggestions = [
                "1. 检查工业机器人（从站）是否开机并运行Modbus服务",
                "2. 确认网络连接正常（IP地址、端口、防火墙）",
                "3. 尝试重启Modbus服务：关闭后重新开启工业通信",
                "4. 如持续断开，请联系设备供应商或检查硬件连接"
            ]

            for suggestion in suggestions:
                ttk.Label(suggest_frame, text=suggestion, wraplength=450).pack(anchor=tk.W, pady=2)

            # 按钮区域
            btn_frame = ttk.Frame(main_frame)
            btn_frame.pack(fill=tk.X)

            def on_close():
                dialog.destroy()

            def on_stop_and_close():
                dialog.destroy()
                # 关闭Modbus服务
                self.var_modbus_enabled.set(False)
                self._stop_modbus()

            def on_retry():
                dialog.destroy()
                # 尝试重启Modbus
                self._stop_modbus()
                self.root.after(100, self._start_modbus)

            ttk.Button(btn_frame, text="我知道了", command=on_close, width=12).pack(side=tk.RIGHT, padx=5)
            ttk.Button(btn_frame, text="停止服务", command=on_stop_and_close, width=12).pack(side=tk.RIGHT, padx=5)
            ttk.Button(btn_frame, text="🔄 重试连接", command=on_retry, width=12).pack(side=tk.RIGHT, padx=5)

            # 自动聚焦到对话框
            dialog.focus_set()

            # 日志记录
            self._log_industry(
                f"[系统] ⚠️ 已弹出Modbus断连提醒窗口 | "
                f"时间:{time_str} | "
                f"错误:[{disconnect_info.error_type}] {disconnect_info.error_msg[:50]}..."
            )

        except Exception as e:
            # 如果弹窗显示失败，至少在日志中记录
            self._log_industry(f"[错误] 显示断连弹窗失败: {e}")

    def _stop_modbus(self) -> None:
        if self._modbus_server and self._modbus_server.is_running:
            self._modbus_server.stop()
            self._log_industry("Modbus 主站已断开")
        self.lbl_modbus_status.config(text="[未启动]", foreground="gray")
        self.update_status_to_apis(modbus_running=False)

    def _start_web_api(self) -> None:
        try:
            from src.web_api import create_web_api
            self._web_api_server = create_web_api({
                "host": self.var_web_host.get(),
                "port": int(self.var_web_port.get()),
            })
            self._web_api_server.on_trigger_capture(self._handle_api_trigger)
            self._web_api_server.on_get_items(self._api_get_items)
            self._web_api_server.on_get_stats(self._api_get_stats)
            ok = self._web_api_server.start()
            if ok:
                url = self._web_api_server.url
                self.lbl_web_status.config(text="[运行中]", foreground="green")
                self.lbl_web_url.config(text=url)
                self._log_industry(f"Web API 已启动: {url}")
                self._log_industry(f"MES 嵌入地址: {url}/embed")
                self.update_status_to_apis(web_server_running=True)
            else:
                reason = getattr(self._web_api_server, '_last_error', '未知错误')
                self.var_webapi_enabled.set(False)
                self.lbl_web_status.config(text="[启动失败]", foreground="red")
                self._log_industry(f"Web API 启动失败: {reason}（提示: pip install flask flask-socketio flask-cors）")
        except Exception as e:
            self.var_webapi_enabled.set(False)
            self.lbl_web_status.config(text="[错误]", foreground="red")
            self._log_industry(f"Web API 错误: {e}")

    def _stop_web_api(self) -> None:
        if self._web_api_server and self._web_api_server.is_running:
            self._web_api_server.stop()
            self._log_industry("Web API 已停止")
        self.lbl_web_status.config(text="[未启动]", foreground="gray")
        self.lbl_web_url.config(text="--")
        self.update_status_to_apis(web_server_running=False)

    def _on_start_all_services(self) -> None:
        self.var_modbus_enabled.set(True)
        self.var_webapi_enabled.set(True)
        self._start_modbus()
        self._start_web_api()

    def _on_stop_all_services(self) -> None:
        self.var_modbus_enabled.set(False)
        self.var_webapi_enabled.set(False)
        self._stop_modbus()
        self._stop_web_api()

    def _handle_modbus_trigger(self) -> None:
        """Callback when FANUC robot triggers a capture via Modbus register 40701."""
        self._log_industry("[Modbus] 收到机器人触发信号，启动连拍模式...")
        try:
            self.root.after(0, self._start_modbus_burst_capture)
            self._log_industry("[Modbus] 已调度连拍任务到主线程")
        except Exception as e:
            self._log_industry(f"[Modbus] 调度失败: {e}")

    def _start_modbus_burst_capture(self) -> None:
        """启动Modbus连拍模式：连拍5次，取最优值发送"""
        self._log_industry(f"[Modbus] ========== 开始执行连拍流程 ==========")
        
        # 检查摄像头状态（通过 _cap 是否存在来判断）
        camera_ok = self.camera is not None and self.camera._cap is not None
        self._log_industry(f"[Modbus] 摄像头状态: {'已打开' if camera_ok else '未打开'}")
        if not camera_ok:
            self._log_industry("[Modbus] ❌ 错误: 摄像头未打开，无法拍照")
            if self._modbus_server and self._modbus_server.is_running:
                try:
                    self._modbus_server.set_result(item_id=0, status=2, item_name="摄像头未打开", confidence=0.0)
                except Exception:
                    pass
            return
        
        # 检查模型状态
        model_ok = self.engine.is_loaded
        self._log_industry(f"[Modbus] 模型状态: {'已加载' if model_ok else '未加载'}")
        if not model_ok:
            self._log_industry("[Modbus] ❌ 错误: 模型未加载，无法识别")
            if self._modbus_server and self._modbus_server.is_running:
                try:
                    self._modbus_server.set_result(item_id=0, status=2, item_name="模型未加载", confidence=0.0)
                except Exception:
                    pass
            return
        
        # 初始化连拍模式
        self._modbus_burst_mode = True
        self._modbus_burst_results = []
        self._modbus_burst_current = 0

        # ★ 关键修复：清空之前的连拍预览数据（确保只保留最新5帧）
        self._burst_preview_images.clear()
        self._log_industry("[Modbus] 已清空旧连拍数据，开始新的连拍")

        self._log_industry(f"[Modbus] ✅ 初始化完成，开始连拍 {self._modbus_burst_count} 次 (间隔100ms)")
        
        # 立即开始第一次拍摄（不使用after，直接调用）
        try:
            self._modbus_burst_single_shot()
            self._log_industry("[Modbus] 第一次拍摄已触发")
        except Exception as e:
            self._log_industry(f"[Modbus] 触发第一次拍摄失败: {e}")

    def _modbus_burst_single_shot(self) -> None:
        """执行单次连拍"""
        if not hasattr(self, '_modbus_burst_mode') or not self._modbus_burst_mode:
            return

        if self._modbus_burst_current >= self._modbus_burst_count:
            # 连拍完成，计算最优值并发送
            self._finish_modbus_burst()
            return

        self._modbus_burst_current += 1
        current_shot = self._modbus_burst_current
        self._log_industry(f"[Modbus] ========== 连拍第 {current_shot}/{self._modbus_burst_count} 次 ==========")

        try:
            # 执行单次拍照识别（不弹窗）
            path = self.camera.save_snapshot(self.capture_dir)
            if path is None:
                self._log_industry(f"[Modbus] 第 {current_shot} 次拍照失败")
                self._modbus_burst_results.append(0)  # 0表示失败/无物品
                # ★ 保存失败的记录
                self._burst_preview_images.append({
                    "image": None,
                    "item_id": 0,
                    "item_name": "拍照失败",
                    "timestamp": dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                })
            else:
                img = cv2.imread(str(path))
                if img is None:
                    self._log_industry(f"[Modbus] 第 {current_shot} 次图片读取失败")
                    self._modbus_burst_results.append(0)
                    # ★ 保存读取失败的记录
                    self._burst_preview_images.append({
                        "image": None,
                        "item_id": 0,
                        "item_name": "图片读取失败",
                        "timestamp": dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    })
                else:
                    # 执行识别
                    detect_img = img.copy()
                    dets = self.engine.predict(detect_img, conf_threshold=self._current_conf_threshold(), iou_threshold=self._current_iou_threshold())

                    # ROI过滤
                    if self._roi_rect is not None and dets:
                        rx, ry, rw, rh = self._roi_rect
                        ih, iw = img.shape[:2]
                        rx1 = max(0, min(rx, iw - 1))
                        ry1 = max(0, min(ry, ih - 1))
                        rx2 = max(0, min(rx + rw, iw))
                        ry2 = max(0, min(ry + rh, ih))
                        filtered = []
                        for det in dets:
                            dx1, dy1, dx2, dy2 = det.xyxy
                            ix1 = max(dx1, rx1)
                            iy1 = max(dy1, ry1)
                            ix2 = min(dx2, rx2)
                            iy2 = min(dy2, ry2)
                            if ix1 < ix2 and iy1 < iy2:
                                filtered.append(det)
                        dets = filtered

                    outcome = pick_best_detection(dets, self._current_conf_threshold(), self.catalog)

                    if outcome.kind == "success":
                        item_id = outcome.item.id
                        item_name = outcome.item.name
                        self._modbus_burst_results.append(item_id)
                        self._log_industry(f"[Modbus] 第 {current_shot} 次结果: {item_name} (ID={item_id})")

                        # ★ 保存成功识别的图像和结果（带检测框）
                        display_img = img.copy()

                        # 使用PIL绘制检测框和中文标签（OpenCV不支持中文）
                        from PIL import Image, ImageDraw, ImageFont

                        pil_img = Image.fromarray(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
                        draw = ImageDraw.Draw(pil_img)

                        # 尝试加载中文字体（Windows系统）
                        try:
                            font = ImageFont.truetype("msyh.ttc", 20)  # 微软雅黑
                        except Exception:
                            try:
                                font = ImageFont.truetype("simhei.ttf", 20)  # 黑体
                            except Exception:
                                font = ImageFont.load_default()

                        for det in dets:
                            x1, y1, x2, y2 = [int(v) for v in det.xyxy]
                            color_rgb = (0, 255, 0)  # 绿色

                            # 绘制矩形框
                            draw.rectangle([(x1, y1), (x2, y2)], outline=color_rgb, width=2)

                            # ★ 绘制中文标签：物品名称 + 置信度
                            confidence_pct = det.confidence * 100
                            label_text = f"{item_name} {confidence_pct:.1f}%"

                            # 获取文本尺寸
                            bbox = draw.textbbox((0, 0), label_text, font=font)
                            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

                            # 绘制标签背景
                            label_y1 = max(0, y1 - th - 8)
                            label_y2 = y1
                            draw.rectangle([(x1, label_y1), (x1 + tw + 8, label_y2)], fill=color_rgb)

                            # 绘制文字（白色）
                            draw.text((x1 + 4, label_y1), label_text, fill=(255, 255, 255), font=font)

                        # 转换回OpenCV格式
                        display_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                        self._burst_preview_images.append({
                            "image": display_img,
                            "item_id": item_id,
                            "item_name": item_name,
                            "timestamp": dt.datetime.now().strftime("%H:%M:%S.%f")[:-3],
                            "confidence": det.confidence if dets else 0
                        })
                    else:
                        self._modbus_burst_results.append(0)
                        self._log_industry(f"[Modbus] 第 {current_shot} 次结果: 未检测到有效目标 (kind={outcome.kind})")

                        # ★ 保存未检测到目标的图像
                        self._burst_preview_images.append({
                            "image": img.copy(),
                            "item_id": 0,
                            "item_name": "未检测到物品",
                            "timestamp": dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                        })
        except Exception as e:
            self._modbus_burst_results.append(0)
            self._log_industry(f"[Modbus] 第 {current_shot} 次异常: {e}")
            # ★ 保存异常记录
            self._burst_preview_images.append({
                "image": None,
                "item_id": 0,
                "item_name": f"异常: {str(e)[:20]}",
                "timestamp": dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
            })

        # 延迟100ms后进行下一次拍摄
        self.root.after(100, self._modbus_burst_single_shot)

    def _finish_modbus_burst(self) -> None:
        """完成连拍，计算最优值并发送结果"""
        self._modbus_burst_mode = False

        results = self._modbus_burst_results
        self._log_industry(f"[Modbus] 连拍完成！结果: {results}")

        # 计算众数（出现次数最多的值）
        best_item_id = self._get_mode_value(results)

        # 获取物品名称
        item_name = "未知"
        for it in self.catalog.all_items():
            if it.id == best_item_id:
                item_name = it.name
                break
        if best_item_id == 0:
            item_name = "传送带无物品"

        # 确定状态码
        modbus_status = 0 if best_item_id > 0 else 1

        self._log_industry(f"[Modbus] 最优结果: ID={best_item_id} | {item_name}")

        # ⭐ 更新图像识别页面的识别结果显示（投票选举结果）
        self._update_result_display_for_burst(results, best_item_id, item_name)

        # 发送到Modbus
        if self._modbus_server and self._modbus_server.is_running:
            try:
                self._modbus_server.set_result(
                    item_id=best_item_id,
                    status=modbus_status,
                    item_name=item_name,
                    confidence=1.0
                )
                self.lbl_mb_result.config(
                    text=f"连拍{len(results)}次: {results} → 最优ID={best_item_id} ({item_name})",
                    foreground="green"
                )
                self._log_industry(f"[Modbus] 结果已发送到寄存器")
            except Exception as e:
                self._log_industry(f"[Modbus] 发送失败: {e}")

    def _update_result_display_for_burst(self, results: List[int], best_item_id: int, best_item_name: str) -> None:
        """更新图像识别页面的识别结果区域，显示投票选举详情"""

        from collections import Counter

        # 构建每次结果的详细信息（转换为物品名称）
        result_details = []
        for i, item_id in enumerate(results, 1):
            name = "无/失败"
            for it in self.catalog.all_items():
                if it.id == item_id:
                    name = it.name
                    break
            if item_id == 0:
                name = "无物品"
            result_details.append(f"第{i}次: {name}")

        # 统计投票情况
        counter = Counter(results)
        vote_stats = []
        for item_id, count in counter.most_common():
            name = "未知"
            for it in self.catalog.all_items():
                if it.id == item_id:
                    name = it.name
                    break
            if item_id == 0:
                name = "无物品"
            is_winner = (item_id == best_item_id)
            marker = "✅" if is_winner else "  "
            vote_stats.append(f"{marker} {name}: {count}票 ({count}/{len(results)})")

        # 构建显示文本
        display_text = f"""📊 Modbus连拍投票结果

━━━━━━━━━━━━━━━━━━━
🎯 最优结果: {best_item_name}
   (ID={best_item_id})

📝 连拍详情 ({len(results)}次):
{chr(10).join(result_details)}

🗳️ 投票统计:
{chr(10).join(vote_stats)}
━━━━━━━━━━━━━━━━━━━"""

        # 更新识别结果显示
        self.result_var.set(display_text)

        # 同时在日志中记录
        self._log_industry(
            f"[识别] 📊 投票选举完成 | "
            f"最优:{best_item_name}(ID={best_item_id}) | "
            f"原始结果:{results}"
        )

    def _get_mode_value(self, values: List[int]) -> int:
        """获取列表中的众数（出现次数最多的值）"""
        if not values:
            return 0
        
        from collections import Counter
        counter = Counter(values)
        # 返回出现次数最多的值，如果多个值出现次数相同，返回第一个
        mode_value, count = counter.most_common(1)[0]
        return mode_value

    def _handle_api_trigger(self) -> dict:
        """Callback when MES triggers capture via REST API."""
        self._log_industry("[API] 收到 MES 触发信号，正在拍照...")
        self.root.after(0, self.on_capture)
        return {"triggered": True}

    def _api_get_items(self) -> list:
        """Return configured items for API."""
        return [{"id": it.id, "name": it.name, "class_index": it.class_index, "order_type": it.order_type}
                for it in self.catalog.all_items()]

    def _api_get_stats(self) -> dict:
        """Return stats for API."""
        total = len(self._history_records)
        success = sum(1 for r in self._history_records if r.get("id") != "-")
        empty = sum(1 for r in self._history_records if r.get("name") in ["传送带无物品", "未检测到有效目标"])
        return {
            "total_recognitions": total,
            "success_count": success,
            "empty_count": empty,
            "fps": getattr(self, '_fps', 0.0),
        }

    def update_status_to_apis(self, **kwargs) -> None:
        """Push status updates to Web API."""
        if self._web_api_server and self._web_api_server.is_running:
            try:
                self._web_api_server.update_status(**kwargs)
            except Exception:
                pass

    def sync_result_to_apis(self, outcome) -> None:
        """Sync recognition result to Modbus registers and Web API."""
        self._log_industry(f"[sync] kind={outcome.kind} text={getattr(outcome, 'display_text', '?')}")
        if outcome.kind == "success":
            item_id = outcome.item.id
            item_name = outcome.item.name
            confidence = outcome.detection.confidence if outcome.detection else 0.0
            modbus_status = 0
            api_status = "success"
        elif outcome.kind == "empty":
            item_id = 0
            item_name = "传送带无物品"
            confidence = 0.0
            modbus_status = 1
            api_status = "no_item"
        else:
            item_id = 0
            item_name = ""
            confidence = 0.0
            modbus_status = 2
            api_status = "error"

        if self._modbus_server and self._modbus_server.is_running:
            try:
                self._modbus_server.set_result(item_id=item_id, status=modbus_status,
                                                item_name=item_name, confidence=confidence)
                self.lbl_mb_result.config(
                    text=f"ID={item_id} | {item_name} | {(confidence*100):.0f}% | status={modbus_status}",
                    foreground="green" if modbus_status == 0 else ("orange" if modbus_status == 1 else "red"),
                )
            except Exception as e:
                self._log_industry(f"Modbus 写入错误: {e}")

        if self._web_api_server and self._web_api_server.is_running:
            try:
                self._web_api_server.set_result(
                    item_id=item_id, item_name=item_name,
                    confidence=confidence, status=api_status,
                )
            except Exception:
                pass

    def _open_url(self) -> None:
        import webbrowser
        url = self.lbl_web_url.cget("text")
        if url and url != "--":
            webbrowser.open(url)

    def _build_tab_help(self, parent: ttk.Frame) -> None:
        st = scrolledtext.ScrolledText(parent, wrap=tk.WORD, font=("Microsoft YaHei UI", 10), height=32)
        st.pack(fill=tk.BOTH, expand=True)
        st.insert(tk.END, HELP_TEXT)
        st.config(state=tk.DISABLED)

    def _init_item_picker(self) -> None:
        all_items = [it for it in self.catalog.all_items() if it.class_index > 0]
        values = [f"{it.class_index} | {it.id}:{it.name}" for it in all_items]
        self.cmb_item_pick["values"] = values
        if values:
            self.var_item_pick.set(values[0])

        sample_values = ["全部"] + values
        self.sample_filter["values"] = sample_values
        if sample_values:
            self.sample_filter.set(sample_values[0])

    def _parse_item_class(self) -> int:
        raw = (self.var_item_pick.get() or "").strip()
        return int(raw.split("|", 1)[0].strip())

    def _model_path_display(self) -> str:
        try:
            return self.engine.model_path.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            return str(self.engine.model_path.resolve())

    def _resolve_model_path(self, s: str) -> Path:
        p = Path(s.strip())
        return p.resolve() if p.is_absolute() else (self.project_root / p).resolve()

    def _model_status_text(self) -> str:
        p = self._resolve_model_path(self.var_model_path.get())
        return "当前权重路径: 文件存在" if p.is_file() else "当前权重路径: 文件不存在"

    def _current_conf_threshold(self) -> float:
        try:
            val = float(self.var_conf.get())
            return max(0.05, min(0.95, val))
        except:
            return 0.35

    def _current_iou_threshold(self) -> float:
        try:
            val = float(self.var_iou.get())
            return max(0.05, min(0.95, val))
        except:
            return 0.5

    def _sync_inference_from_ui(self) -> None:
        self.use_pretrained_fallback = bool(self.var_fallback.get())

    def refresh_model_list(self) -> None:
        candidates = []
        
        models_from_dir = sorted(self.models_dir.glob("*.pt"), reverse=True)
        candidates.extend(models_from_dir)
        
        default_p = self.project_root / "weights" / "best.pt"
        if default_p.is_file() and default_p not in candidates:
            candidates.append(default_p)
        
        values = []
        seen = set()
        for p in candidates:
            rp = p.resolve()
            if str(rp) in seen:
                continue
            seen.add(str(rp))
            
            try:
                rel_path = rp.relative_to(self.project_root)
                display_name = rel_path.as_posix()
                
                if "models/" in display_name or "models\\" in display_name:
                    filename = rp.stem
                    if filename.startswith("model_"):
                        try:
                            time_str = filename.replace("model_", "")
                            dt_obj = dt.datetime.strptime(time_str, "%Y%m%d_%H%M%S")
                            friendly_time = dt_obj.strftime("%m-%d %H:%M")
                            display_name = f"{friendly_time} 训练 ({rp.name})"
                        except:
                            display_name = f"📦 {rp.name}"
                    else:
                        display_name = f"📦 {rp.name}"
                elif "weights" in display_name:
                    display_name = f"⚙️ 默认模型 (best.pt)"
                else:
                    display_name = str(p)
                
                values.append(display_name)
                
            except ValueError:
                values.append(str(p))
        
        if hasattr(self, 'cmb_models'):
            self.cmb_models["values"] = values
            if values and not self.var_model_pick.get():
                self.var_model_pick.set(values[0])
        
        self._model_path_to_display_map = {}
        for i, p in enumerate(candidates):
            if i < len(values):
                rp = p.resolve()
                try:
                    key = rp.relative_to(self.project_root).as_posix()
                except ValueError:
                    key = str(p)
                self._model_path_to_display_map[values[i]] = str(rp)

    def on_switch_model_quick(self) -> None:
        pick = self.var_model_pick.get().strip()
        if not pick:
            messagebox.showwarning("提示", "请先选择模型。")
            return
        
        if hasattr(self, '_model_path_to_display_map') and pick in self._model_path_to_display_map:
            actual_path = self._model_path_to_display_map[pick]
            self.var_model_path.set(actual_path)
        else:
            self.var_model_path.set(pick)
        
        self.on_apply_model_settings()

    def on_browse_model(self) -> None:
        path = filedialog.askopenfilename(title="选择YOLO权重", filetypes=[("PyTorch", "*.pt"), ("All", "*.*")])
        if path:
            self.var_model_path.set(path)
            self.lbl_model_status.config(text=self._model_status_text())

    def on_apply_model_settings(self) -> None:
        self._sync_inference_from_ui()
        path = self._resolve_model_path(self.var_model_path.get())
        self.engine.set_weights_path(path)
        try:
            fb = self.fallback if self.use_pretrained_fallback else None
            self.engine.load(fallback_pretrained=fb)
        except FileNotFoundError:
            friendly_msg = (
                "❌ 找不到模型文件\n\n"
                "文件位置：{}\n\n"
                "🔧 解决方法（选择一个）：\n\n"
                "1️⃣ 使用基础模式（推荐新手）\n"
                "   → 勾选「无自定义模型时使用预训练联调」\n"
                "   → 再点击「应用模型设置」\n\n"
                "2️⃣ 训练一个新模型\n"
                "   → 切换到「模型与训练」标签页\n"
                "   → 点击「新建训练任务」并采集样本训练\n\n"
                "3️⃣ 手动指定其他模型文件\n"
                "   → 点击「浏览…」选择已有的 .pt 文件"
            ).format(path)
            messagebox.showerror("模型未找到", friendly_msg)
            self.lbl_model_status.config(text=self._model_status_text())
            return
        except Exception as e:
            error_str = str(e)
            if "model" in error_str.lower() or "weight" in error_str.lower():
                friendly_msg = (
                    "⚠️ 模型加载出现问题\n\n"
                    "技术详情：{}\n\n"
                    "💡 建议：\n"
                    "• 检查模型文件是否损坏\n"
                    "• 尝试使用「预训练联调」选项\n"
                    "• 或重新训练一个新模型"
                ).format(error_str)
            else:
                friendly_msg = f"加载失败：{error_str}"
            messagebox.showerror("加载失败", friendly_msg)
            self.lbl_model_status.config(text=self._model_status_text())
            return
        self.lbl_model_status.config(text=self._model_status_text())
        self.var_active_model.set(self._model_path_display())
        self.model_status_label.config(text=f"✅ 模型已就绪: {Path(path).name}")
        self.refresh_model_list()
        
        # 友好提示（只在成功时显示一次）
        if not hasattr(self, '_model_load_success_shown'):
            self._model_load_success_shown = True
            # 不弹窗，只更新状态栏
            self.status_label.config(text=f"✅ 模型加载成功 | 就绪")

    def on_save_user_settings(self) -> None:
        self._sync_inference_from_ui()
        user_path = self.project_root / "config" / "user_settings.yaml"
        existing = {}
        if user_path.is_file():
            existing = yaml.safe_load(user_path.read_text(encoding="utf-8")) or {}
        if not isinstance(existing, dict):
            existing = {}
        
        # 保存推理（模型）设置
        inf = existing.get("inference", {}) if isinstance(existing.get("inference", {}), dict) else {}
        p = self._resolve_model_path(self.var_model_path.get())
        try:
            inf["model_path"] = p.relative_to(self.project_root).as_posix()
        except ValueError:
            inf["model_path"] = str(p)
        inf["conf_threshold"] = self._current_conf_threshold()
        inf["iou_threshold"] = self._current_iou_threshold()
        inf["use_pretrained_fallback"] = self.use_pretrained_fallback
        existing["inference"] = inf
        
        # 保存Modbus通信设置（新增记忆功能）
        modbus_cfg = {
            "host": self.var_mb_host.get().strip(),
            "port": int(self.var_mb_port.get()),
            "enabled": bool(self.var_modbus_enabled.get())
        }
        existing["modbus"] = modbus_cfg
        
        # 保存Web API设置
        webapi_cfg = {
            "host": self.var_web_host.get().strip() if hasattr(self, 'var_web_host') else "0.0.0.0",
            "port": int(self.var_web_port.get()) if hasattr(self, 'var_web_port') else 8080,
            "enabled": bool(self.var_webapi_enabled.get()) if hasattr(self, 'var_webapi_enabled') else False
        }
        existing["web_api"] = webapi_cfg
        
        save_yaml(user_path, existing)
        
        # 显示保存成功信息（包含Modbus配置）
        save_msg = (
            f"已写入: {user_path}\n\n"
            f"✅ 已保存以下设置:\n"
            f"   • 模型路径: {inf.get('model_path', 'N/A')}\n"
            f"   • 识别置信度: {inf.get('conf_threshold', 'N/A')}\n"
            f"   • Modbus地址: {modbus_cfg['host']}:{modbus_cfg['port']}\n"
            f"   • Web API: {webapi_cfg['host']}:{webapi_cfg['port']}"
        )
        messagebox.showinfo("✅ 配置已保存", save_msg)

    def _ensure_split_dirs(self, ds: Path) -> None:
        for p in [ds / "images" / "train", ds / "images" / "val", ds / "labels" / "train", ds / "labels" / "val"]:
            p.mkdir(parents=True, exist_ok=True)

    def _set_sample_stat(self) -> None:
        if self.current_task_dataset_root is None:
            self.var_sample_stat.set("样本数: train=0, val=0")
            return
        ds = self.current_task_dataset_root
        train_n = len(list((ds / "images" / "train").glob("*.jpg")))
        val_n = len(list((ds / "images" / "val").glob("*.jpg")))
        self.var_sample_stat.set(f"样本数: train={train_n}, val={val_n}")

    def on_create_training_task(self) -> None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        task = self.project_root / "training_tasks" / f"task_{stamp}"
        ds = task / "dataset"
        self._ensure_split_dirs(ds)
        self.current_task_dir = task
        self.current_task_dataset_root = ds
        self._sample_count = 0
        self.var_task_name.set(task.name)
        self._set_sample_stat()
        
        # 友好的创建成功提示
        success_msg = (
            "✅ 训练任务已创建！\n\n"
            f"任务名称：{task.name}\n"
            f"保存位置：{task}\n\n"
            "📝 接下来的步骤：\n\n"
            "1️⃣ 采集训练样本（推荐使用「采集模式」）\n"
            "   • 打开摄像头 → 点击「进入采集模式」\n"
            "   • 选择要标注的物品类型 → 按空格键拍照框选\n\n"
            "2️⃣ 生成数据配置\n"
            "   • 采集完成后点击「生成任务数据配置」\n\n"
            "3️⃣ 开始训练\n"
            "   • 点击「训练当前任务模型」\n"
            "   • 等待训练完成，模型会自动加载！\n\n"
            "💡 小提示：建议每种物品至少采集 20-50 张不同角度的照片"
        )
        messagebox.showinfo("任务创建成功", success_msg)
        
        self.txt_train_log.insert(tk.END, f"\n{'='*50}\n✅ 新建训练任务: {task.name}\n时间: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n位置: {task}\n{'='*50}\n\n")
        self.txt_train_log.see(tk.END)
        self._refresh_train_task_list()
        self._refresh_task_list_for_samples()
        self._refresh_sample_browser()

    def _parse_device_index(self) -> int:
        raw = (self.camera_var.get() or "").strip()
        if not raw:
            return int(self.camera.device_index)
        if "—" in raw:
            raw = raw.split("—", 1)[0].strip()
        return int(raw.split()[0])

    def _grab_frame_for_collect(self):
        snap = self.camera.snapshot()
        if snap is not None:
            return snap
        idx = self._parse_device_index()
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
        try:
            if not cap.isOpened():
                return None
            ok, frame = cap.read()
            return frame if ok and frame is not None else None
        finally:
            cap.release()

    def on_collect_and_label(self) -> None:
        if self.current_task_dataset_root is None:
            friendly_msg = (
                "需要先创建训练任务\n\n"
                "训练任务是存放样本数据的容器\n\n"
                "🔧 请按以下步骤操作：\n\n"
                "1. 切换到「模型与训练」标签页\n"
                "2. 点击「新建训练任务」按钮\n"
                "3. 创建成功后再回来采集样本"
            )
            messagebox.showwarning("提示", friendly_msg)
            return
        try:
            cls_idx = self._parse_item_class()
        except Exception:
            friendly_msg = (
                "请先选择要标注的物品类型\n\n"
                "物品类型告诉程序这张照片里是什么东西\n\n"
                "🔧 操作方法：\n"
                "• 在「标注物品」下拉框中选择一个物品名称\n"
                "• 如果列表为空，先去「物品管理」标签页添加物品"
            )
            messagebox.showerror("未选择物品", friendly_msg)
            return
        frame = self._grab_frame_for_collect()
        if frame is None:
            friendly_msg = (
                "无法获取摄像头画面\n\n"
                "可能的原因：\n"
                "• 摄像头未打开或已关闭\n"
                "• 摄像头被其他程序占用\n"
                "• 设备连接问题\n\n"
                "🔧 请尝试：\n"
                "1. 回到「实时识别」标签页\n"
                "2. 点击「打开摄像头」\n"
                "3. 确认画面正常后再采集"
            )
            messagebox.showerror("无法拍照", friendly_msg)
            return
        roi = cv2.selectROI("框选目标（回车确认，Esc取消）", frame, False, False)
        cv2.destroyWindow("框选目标（回车确认，Esc取消）")
        x, y, w, h = [int(v) for v in roi]
        if w <= 1 or h <= 1:
            # 用户取消了框选，不显示任何提示
            return
        ih, iw = frame.shape[:2]
        x_c = (x + w / 2.0) / iw
        y_c = (y + h / 2.0) / ih
        wn = w / iw
        hn = h / ih

        split = "val" if (self._sample_count % 5 == 4) else "train"
        self._sample_count += 1
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        ds = self.current_task_dataset_root
        img_path = ds / "images" / split / f"{ts}.jpg"
        lbl_path = ds / "labels" / split / f"{ts}.txt"
        cv2.imwrite(str(img_path), frame)
        lbl_path.write_text(f"{cls_idx} {x_c:.6f} {y_c:.6f} {wn:.6f} {hn:.6f}\n", encoding="utf-8")
        self._set_sample_stat()
        self.result_var.set(f"已采集样本 {img_path.name} ({split})")
        self._refresh_sample_browser()

    def on_toggle_collect_mode(self):
        """切换采集模式"""
        self._collect_mode = not self._collect_mode
        if self._collect_mode:
            self.btn_collect_mode.config(text="退出采集模式 (ESC)")
            self.collect_mode_label.config(text="🎯 采集模式开启 (Space拍照, Enter确认, ESC退出)")
            item_values = [f"{it.class_index} | {it.name}" for it in self.catalog.all_items() if it.class_index > 0]
            self.cmb_collect_item["values"] = item_values
            if item_values:
                self.var_collect_item.set(item_values[0])
            self.collect_item_frame.pack(side=tk.LEFT, padx=(8, 0))
            self.cmb_collect_item.bind("<<ComboboxSelected>>", self._on_collect_item_changed)
            current_item = self.var_collect_item.get().split("|")[-1].strip() if self.var_collect_item.get() else "未选择"
            self.result_var.set(f"✅ 已进入采集模式 - 当前: {current_item} (按Space拍照)")
            self.status_label.config(text=f"采集模式 | 当前物品: {current_item}")
        else:
            self.btn_collect_mode.config(text="进入采集模式")
            self.collect_mode_label.config(text="")
            self.collect_item_frame.pack_forget()
            self.result_var.set("❌ 已退出采集模式")
            self.status_label.config("就绪 | 就绪")

    def _collect_mode_capture(self):
        """采集模式下的拍照流程"""
        if not self._collect_mode:
            return

        if self.current_task_dataset_root is None:
            messagebox.showwarning("提示", "请先新建训练任务。")
            self.on_toggle_collect_mode()
            return

        try:
            raw = (self.var_collect_item.get() or "").strip()
            if not raw:
                messagebox.showerror("错误", "请先选择要采集的物品种类。")
                return
            cls_idx = int(raw.split("|")[0].strip())
        except Exception:
            messagebox.showerror("错误", "请先选择要采集的物品种类。")
            return

        frame = self._grab_frame_for_collect()
        if frame is None:
            self.result_var.set("⚠️ 无法获取画面，请确保摄像头已打开")
            return

        item = self.catalog.resolve(cls_idx)
        item_name = item.name if item else f"类别{cls_idx}"

        self._collect_frame = frame
        self.result_var.set(f"📸 已拍照 [{item_name}]，请在弹出的窗口中框选目标...")

        def do_roi_select():
            roi = cv2.selectROI("框选目标 (Enter确认, Esc取消)", frame, False, False)
            cv2.destroyWindow("框选目标 (Enter确认, Esc取消)")

            self.root.after(0, lambda: self._process_collect_roi(roi, cls_idx, frame))

        threading.Thread(target=do_roi_select, daemon=True).start()

    def _process_collect_roi(self, roi, cls_idx: int, frame):
        """处理采集模式的框选结果"""
        x, y, w, h = [int(v) for v in roi]
        if w <= 1 or h <= 1:
            self.result_var.set("❌ 取消框选")
            return

        ih, iw = frame.shape[:2]
        x_c = (x + w / 2.0) / iw
        y_c = (y + h / 2.0) / ih
        wn = w / iw
        hn = h / ih

        split = "val" if (self._sample_count % 5 == 4) else "train"
        self._sample_count += 1
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        ds = self.current_task_dataset_root
        img_path = ds / "images" / split / f"{ts}.jpg"
        lbl_path = ds / "labels" / split / f"{ts}.txt"
        cv2.imwrite(str(img_path), frame)
        lbl_path.write_text(f"{cls_idx} {x_c:.6f} {y_c:.6f} {wn:.6f} {hn:.6f}\n", encoding="utf-8")

        item = self.catalog.resolve(cls_idx)
        item_name = item.name if item else f"类别{cls_idx}"

        quality = self._analyze_image_quality(frame, roi=roi)
        quality_text = self._format_quality_text(quality, has_target=True)

        self._set_sample_stat()
        overall = quality.get("_overall", {})
        self.result_var.set(f"✅ 已采集: {item_name} (#{self._sample_count}) | 质量: {overall.get('status', '?')} ({overall.get('score', 0):.0%})")
        self.status_label.config(text=f"采集模式 | 已采集 {self._sample_count} 张 | 质量: {overall.get('status', '?')}")
        self._show_quality_popup(img_path.name, quality_text)
        self._refresh_sample_browser()

    # ========== 导入图片标注功能（新增） ==========
    
    def on_import_images_for_labeling(self) -> None:
        """导入图片进行批量标注的主入口（优化版，支持大文件夹）"""
        
        # 检查是否有训练任务
        if self.current_task_dataset_root is None:
            messagebox.showwarning(
                "提示",
                "请先新建训练任务，再导入图片进行标注。\n\n"
                "操作步骤：\n"
                "1. 切换到「模型与训练」标签页\n"
                "2. 点击「新建训练任务」\n"
                "3. 然后再使用「导入图片标注」功能"
            )
            return
        
        # 如果已经在导入模式中，询问是否退出
        if self._import_label_mode:
            result = messagebox.askyesno(
                "确认退出",
                f"当前正在导入标注模式\n"
                f"进度: {self._import_labeled_count}/{self._import_total_count}\n\n"
                f"是否退出导入标注模式？"
            )
            if result:
                self._exit_import_label_mode()
            return
        
        # 打开文件夹选择对话框
        folder_path = filedialog.askdirectory(
            title="选择包含待标注图片的文件夹",
            initialdir=str(Path.home() / "Pictures")
        )
        
        if not folder_path:
            return  # 用户取消了选择
        
        # 显示加载提示（让用户知道在工作）
        self.result_var.set("⏳ 正在扫描文件夹，请稍候...")
        self.status_label.config(text="扫描中...")
        self.root.update_idletasks()  # 强制刷新UI
        
        # ★ 关键优化：使用后台线程扫描文件，避免UI冻结
        import threading
        scan_thread = threading.Thread(
            target=self._scan_folder_async,
            args=(folder_path,),
            daemon=True
        )
        scan_thread.start()
    
    def _scan_folder_async(self, folder_path: str) -> None:
        """后台线程扫描文件夹中的图片"""
        
        try:
            folder = Path(folder_path)
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            
            image_files = []
            
            # 分批扫描，每100张更新一次进度
            for ext in image_extensions:
                files_with_ext = list(folder.glob(f"*{ext}"))
                files_with_ext_upper = list(folder.glob(f"*{ext.upper()}"))
                image_files.extend(files_with_ext)
                image_files.extend(files_with_ext_upper)
                
                # 更新扫描进度（在主线程）
                current_count = len(image_files)
                self.root.after(0, lambda c=current_count: (
                    self.result_var.set(f"⏳ 已发现 {c} 张图片..."),
                    self.root.update_idletasks()
                ))
            
            # 去重并排序（按文件名）
            image_files = sorted(list(set(image_files)), key=lambda p: p.name)
            
            total_count = len(image_files)
            
            # 回到主线程处理结果
            self.root.after(0, lambda: self._on_scan_complete(folder, image_files))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror(
                "扫描失败",
                f"扫描文件夹时出错:\n\n{e}"
            ))
    
    def _on_scan_complete(self, folder: Path, image_files: List[Path]) -> None:
        """扫描完成后的回调"""
        
        if not image_files:
            messagebox.showwarning(
                "未找到图片",
                f"在以下文件夹中未找到支持的图片文件：\n\n{folder}\n\n"
                f"支持的格式：JPG, PNG, BMP, TIFF, WEBP"
            )
            return
        
        # 确认导入
        confirm_msg = (
            f"✅ 扫描完成！找到 {len(image_files)} 张图片\n\n"
            f"📁 文件夹: {folder}\n\n"
            f"🎯 新版标注模式特性：\n"
            f"• 先预览大图，再选择物品类型\n"
            f"• 支持单张图片标注多个目标\n"
            f"• 按 Space 框选当前选中类型的目标\n"
            f"• 切换类型后可继续标注同图的其他目标\n"
            f"• 🖱️ 鼠标滚轮向上 = 上一张图片\n"
            f"• 🖱️ 鼠标滚轮向下 = 下一张图片\n"
            f"• 按 ESC 退出标注模式"
        )
        
        result = messagebox.askyesno("确认导入", confirm_msg)
        if not result:
            return
        
        # 开始导入标注模式
        self._start_import_label_mode(image_files)
    
    def _start_import_label_mode(self, image_list: List[Path]) -> None:
        """启动导入图片标注模式（支持多目标标注）"""

        # 初始化状态
        self._import_label_mode = True
        self._import_image_list = image_list
        self._import_current_index = 0
        self._import_total_count = len(image_list)
        self._import_labeled_count = 0

        # 新增：当前图片已标注的目标列表（支持多目标）
        self._current_image_labels: List[Dict] = []

        # 更新UI状态
        self.btn_import_label.config(text="❌ 退出导入标注 (ESC)")
        self.btn_collect_mode.config(state=tk.DISABLED)

        # 显示物品选择下拉框（放在工具栏）
        item_values = [f"{it.class_index} | {it.name}" for it in self.catalog.all_items() if it.class_index > 0]
        self.cmb_collect_item["values"] = item_values
        if item_values:
            self.var_collect_item.set(item_values[0])
        self.collect_item_frame.pack(side=tk.LEFT, padx=(8, 0))

        # 绑定下拉框变化事件（实时响应）
        self.cmb_collect_item.bind("<<ComboboxSelected>>", self._on_import_item_changed)

        # ★ 新增：绑定鼠标滚轮事件（用于切换图片，不影响其他功能）
        self.root.bind("<MouseWheel>", self._on_import_mousewheel)      # Windows
        self.root.bind("<Button-4>", self._on_import_mousewheel)         # Linux 向上滚动
        self.root.bind("<Button-5>", self._on_import_mousewheel)         # Linux 向下滚动

        # 立即显示第一张图片（大图预览模式）
        self.root.after(100, self._show_current_import_image)

    def _on_import_item_changed(self, event=None) -> None:
        """当用户切换物品类型时更新显示"""
        if not self._import_label_mode:
            return
        # 实时更新状态栏显示
        self._update_import_status_display()

    def _on_import_mousewheel(self, event) -> None:
        """处理导入标注模式下的鼠标滚轮事件（切换图片）"""
        if not self._import_label_mode:
            return

        # 判断滚动方向
        # Windows: event.delta > 0 表示向上滚动（上一张）
        # Linux/Mac: event.num == 4 向上，5 向下
        if event.num == 4 or (hasattr(event, 'delta') and event.delta > 0):
            # 滚轮向上 → 上一张图片
            self._prev_import_image()
        elif event.num == 5 or (hasattr(event, 'delta') and event.delta < 0):
            # 滚轮向下 → 下一张图片
            self._next_import_image()

    def _show_current_import_image(self) -> None:
        """显示当前待标注的图片（支持多目标预览，优化版）"""

        # 检查索引是否有效
        if self._import_current_index >= len(self._import_image_list):
            self._finish_import_labeling()
            return

        # 获取当前图片路径
        current_path = self._import_image_list[self._import_current_index]

        # 显示加载状态（立即响应，不等待）
        idx = self._import_current_index + 1
        total = self._import_total_count
        self.result_var.set(f"⏳ 正在加载 [{idx}/{total}] {current_path.name}...")
        self.status_label.config(text=f"加载图片中... [{idx}/{total}]")
        self.root.update_idletasks()  # 强制刷新UI

        try:
            # 读取图片
            img = cv2.imread(str(current_path))

            if img is None:
                raise ValueError(f"无法读取图片: {current_path}")

            # 保存当前图片数据（用于后续框选）
            self._import_current_image = img
            
            # 新图片：重置已标注目标列表
            self._current_image_labels = []

            # 在视频画布上显示图片（已优化）
            self._display_import_image_on_canvas(img, current_path.name)

            # 更新状态显示（包含已标注目标信息）
            self._update_import_status_display()

        except Exception as e:
            # 加载失败时跳过该图片
            print(f"[警告] 加载图片失败: {current_path.name} - {e}")
            self.result_var.set(f"⚠️ 加载失败: {current_path.name}\n按→跳过或←返回")
            self.root.after(500, self._next_import_image)  # 延迟后自动跳过
    
    def _update_import_status_display(self) -> None:
        """更新导入标注模式的状态显示（包含多目标信息）"""

        if not self._import_label_mode:
            return

        idx = self._import_current_index + 1
        total = self._import_total_count
        labeled_total = self._import_labeled_count

        # 当前文件名
        current_path = self._import_image_list[self._import_current_index] if self._import_current_index < len(self._import_image_list) else Path("未知")

        # 当前选择的物品类型
        raw_item = self.var_collect_item.get()
        item_name = (raw_item.split("|")[-1].strip()) if raw_item else "未选择"

        # 当前图片已标注的目标数量
        current_labeled_count = len(self._current_image_labels)

        # 构建已标注目标列表文本
        labels_text = ""
        if self._current_image_labels:
            labels_text = "\n📦 已标注目标:\n"
            for i, label in enumerate(self._current_image_labels, 1):
                labels_text += f"   {i}. {label['item_name']} (ID={label['cls_idx']})\n"
            labels_text += "\n💡 继续切换类型标注更多目标，或🖱️滚动鼠标切换下一张"
        else:
            labels_text = "\n📦 此图尚未标注任何目标\n💡 选择物品类型后按Space框选"

        # 组装最终显示文本
        result_msg = (
            f"🎯 导入标注模式\n"
            f"{'='*30}\n"
            f"📁 [{idx}/{total}] {current_path.name}\n"
            f"🎯 当前选择: {item_name}\n"
            f"📊 本图已标: {current_labeled_count}个 | 总计: {labeled_total}个"
            f"{labels_text}\n"
            f"{'='*30}\n"
            f"⌨️ Space=框选 | 🖱️ 滚轮上下=切图 | ESC=退出"
        )

        status_msg = f"导入标注 | 总计:{labeled_total} | 当前:[{idx}/{total}] | 目标:{current_labeled_count}个"

        self.result_var.set(result_msg)
        self.status_label.config(text=status_msg)
    
    def _display_import_image_on_canvas(self, img: np.ndarray, filename: str) -> None:
        """在视频画布上显示导入的图片（优化版，提高速度）"""

        # 获取画布尺寸（使用缓存值避免重复查询）
        canvas_width = getattr(self, '_canvas_width', 640)
        canvas_height = getattr(self, '_canvas_height', 480)

        # 实际获取一次
        cw = self.video_canvas.winfo_width()
        ch = self.video_canvas.winfo_height()

        if cw > 1 and ch > 1:
            canvas_width, canvas_height = cw, ch
            self._canvas_width = canvas_width
            self._canvas_height = canvas_height

        # 快速缩放图片
        h, w = img.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        new_w, new_h = int(w * scale), int(h * scale)

        # 使用更快的插值方法（INTER_NEAREST 或 INTER_LINEAR）
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 转换颜色空间
        rgb_img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # 转换为Tkinter可显示的格式
        from PIL import Image, ImageTk
        pil_image = Image.fromarray(rgb_img)
        photo = ImageTk.PhotoImage(image=pil_image)

        # 清除画布并绘制图片和文字（一次性操作）
        self.video_canvas.delete("all")
        self.video_canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=photo,
            anchor=tk.CENTER,
            tags="import_image"
        )

        # 叠加文件名和进度信息
        progress_text = f"[{self._import_current_index + 1}/{self._import_total_count}]"
        self.video_canvas.create_text(
            10, 10,
            text=f"📁 {filename} {progress_text}",
            anchor=tk.NW,
            fill="#00FF00",
            font=("Arial", 11, "bold"),
            tags="import_info"
        )

        # 叠加操作提示（在图片底部）
        hint_text = "⌨️ Space=框选 | 🖱️ 滚轮上下=切图 | ESC=退出"
        self.video_canvas.create_text(
            canvas_width // 2,
            canvas_height - 20,
            text=hint_text,
            anchor=tk.CENTER,
            fill="#FFFF00",
            font=("Arial", 10, "bold"),
            tags="import_hint"
        )

        # 防止图片被垃圾回收
        self._import_photo = photo
    
    def _label_current_import_image(self) -> None:
        """标注当前图片（弹出框选窗口）"""

        if not self._import_label_mode or self._import_current_image is None:
            return

        # 验证物品类型选择
        raw = (self.var_collect_item.get() or "").strip()
        if not raw:
            messagebox.showerror("错误", "请先在上方下拉框中选择要标注的物品种类！")
            return

        try:
            cls_idx = int(raw.split("|")[0].strip())
        except Exception:
            messagebox.showerror("错误", "物品种类格式无效！")
            return

        # 获取物品名称
        item = self.catalog.resolve(cls_idx)
        item_name = item.name if item else f"类别{cls_idx}"

        # 更新状态提示
        self.result_var.set(
            f"📸 正在标注 [{item_name}]...\n"
            f"请在弹出的窗口中用鼠标框选目标区域\n"
            f"✅ 按Enter确认  |  ❌ 按Esc取消"
        )
        self.status_label.config(text=f"正在框选: {item_name}")

        # 在后台线程中打开框选窗口（避免阻塞UI）
        def do_roi_select():
            try:
                roi = cv2.selectROI(
                    f"框选目标 - {item_name} (Enter确认, Esc取消)",
                    self._import_current_image,
                    False,
                    False
                )
                cv2.destroyWindow(f"框选目标 - {item_name} (Enter确认, Esc取消)")

                # 回到主线程处理结果
                self.root.after(0, lambda: self._process_import_roi(roi, cls_idx))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("框选错误", f"框选过程出错:\n{e}"))

        threading.Thread(target=do_roi_select, daemon=True).start()
    
    def _process_import_roi(self, roi, cls_idx: int) -> None:
        """处理导入图片的框选结果（复制原文件到训练任务目录）"""

        import shutil

        x, y, w, h = [int(v) for v in roi]

        # 检查是否取消框选
        if w <= 1 or h <= 1:
            self.result_var.set("❌ 已取消框选 (按 Space 重新标注或 → 跳过)")
            return

        # 获取原始图片和路径
        img = self._import_current_image
        if img is None:
            return

        original_path = self._import_image_list[self._import_current_index]

        # 计算归一化坐标（YOLO格式）
        ih, iw = img.shape[:2]
        x_c = (x + w / 2.0) / iw
        y_c = (y + h / 2.0) / ih
        wn = w / iw
        hn = h / ih

        # 确定保存到train还是val（每5张取1张作为验证集）
        split = "val" if (self._sample_count % 5 == 4) else "train"
        self._sample_count += 1

        ds = self.current_task_dataset_root

        # 使用原文件名（保留原始名称，便于追溯来源）
        original_filename = original_path.stem  # 不含扩展名
        original_ext = original_path.suffix      # 如 .jpg

        # 构建目标路径（使用原文件名）
        target_img_name = f"{original_filename}{original_ext}"
        target_lbl_name = f"{original_filename}.txt"

        img_path = ds / "images" / split / target_img_name
        lbl_path = ds / "labels" / split / target_lbl_name

        # 确保目录存在
        img_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)

        # 处理文件名冲突（如果已存在同名文件）
        counter = 1
        while img_path.exists():
            # 文件已存在，添加序号后缀
            target_img_name = f"{original_filename}_{counter}{original_ext}"
            target_lbl_name = f"{original_filename}_{counter}.txt"
            img_path = ds / "images" / split / target_img_name
            lbl_path = ds / "labels" / split / target_lbl_name
            counter += 1

        try:
            # 复制原文件到训练任务目录（不修改原文件！）
            shutil.copy2(str(original_path), str(img_path))

            # 保存标签文件
            lbl_path.write_text(
                f"{cls_idx} {x_c:.6f} {y_c:.6f} {wn:.6f} {hn:.6f}\n",
                encoding="utf-8"
            )

            copy_status = "✅ 已复制"
        except Exception as e:
            # 如果复制失败，回退到重新编码保存
            cv2.imwrite(str(img_path), img)
            lbl_path.write_text(
                f"{cls_idx} {x_c:.6f} {y_c:.6f} {wn:.6f} {hn:.6f}\n",
                encoding="utf-8"
            )
            copy_status = f"⚠️ 复制失败，已重新编码: {e}"

        # 获取物品名称
        item = self.catalog.resolve(cls_idx)
        item_name = item.name if item else f"类别{cls_idx}"

        # 更新计数器
        self._import_labeled_count += 1
        
        # ★ 关键：将本次标注记录到当前图片的目标列表（支持多目标）
        label_record = {
            'cls_idx': cls_idx,
            'item_name': item_name,
            'bbox': (x, y, w, h),  # 原始坐标（用于在图上显示）
            'split': split,
            'img_file': target_img_name,
            'lbl_file': target_lbl_name
        }
        self._current_image_labels.append(label_record)

        # 更新样本统计和浏览器
        self._set_sample_stat()
        self._refresh_sample_browser()

        # ★ 不自动切换下一张！让用户决定是继续标注还是切换
        # 更新状态显示，提示用户当前图片已标注的所有目标
        self._update_import_status_display()
    
    def _next_import_image(self) -> None:
        """切换到下一张图片"""

        if not self._import_label_mode:
            return

        # 检查是否已经是最后一张
        if self._import_current_index >= len(self._import_image_list) - 1:
            # 所有图片已完成
            self._finish_import_labeling()
            return

        # 移动到下一张
        self._import_current_index += 1

        # 显示下一张并更新状态
        self.result_var.set(f"⏳ 正在加载下一张 [{self._import_current_index + 1}/{self._import_total_count}]...")
        self.root.update_idletasks()
        self._show_current_import_image()

    def _prev_import_image(self) -> None:
        """切换到上一张图片"""

        if not self._import_label_mode:
            return

        # 不能往前超过第一张
        if self._import_current_index <= 0:
            self.result_var.set("⚠️ 已经是第一张图片了")
            self.status_label.config(text="已是第一张")
            return

        # 移动到上一张
        self._import_current_index -= 1

        # 显示上一张并更新状态
        self.result_var.set(f"⏳ 正在加载上一张 [{self._import_current_index + 1}/{self._import_total_count}]...")
        self.root.update_idletasks()
        self._show_current_import_image()
    
    def _finish_import_labeling(self) -> None:
        """完成所有图片的标注"""
        
        # 显示完成信息
        completion_msg = (
            f"🎉 导入标注完成！\n\n"
            f"📊 统计信息：\n"
            f"   • 总图片数: {self._import_total_count}\n"
            f"   • 已标注数: {self._import_labeled_count}\n"
            f"   • 跳过数: {self._import_total_count - self._import_labeled_count}\n\n"
            f"✅ 所有标注已保存到数据集目录\n\n"
            f"下一步建议：\n"
            f"1. 点击「生成任务数据配置」更新数据配置\n"
            f"2. 点击「训练当前任务模型」开始训练"
        )
        
        messagebox.showinfo("标注完成", completion_msg)
        
        # 退出导入模式
        self._exit_import_label_mode()
    
    def _exit_import_label_mode(self) -> None:
        """退出导入图片标注模式"""

        # ★ 解绑鼠标滚轮事件（必须在重置状态之前）
        try:
            self.root.unbind("<MouseWheel>")
            self.root.unbind("<Button-4>")
            self.root.unbind("<Button-5>")
        except Exception:
            pass

        # 重置状态（必须在最前面，让全局快捷键处理函数检测到模式已退出）
        self._import_label_mode = False
        self._import_image_list = []
        self._import_current_index = 0
        self._import_current_image = None
        self._import_total_count = 0
        self._import_labeled_count = 0

        # 清理多目标列表
        if hasattr(self, '_current_image_labels'):
            self._current_image_labels = []

        # 恢复UI
        self.btn_import_label.config(text="📁 导入图片标注")
        self.btn_collect_mode.config(state=tk.NORMAL)

        # 隐藏物品选择框
        self.collect_item_frame.pack_forget()

        # 清空画布（让摄像头画面恢复正常显示）
        self.video_canvas.delete("all")

        # 恢复结果显示
        self.result_var.set("已退出导入标注模式")
        self.status_label.config(text="就绪 | 就绪")

        print("[导入标注] 已退出导入标注模式，所有功能已恢复正常")

    def on_generate_dataset_yaml(self) -> None:
        if self.current_task_dataset_root is None or self.current_task_dir is None:
            messagebox.showwarning("提示", "请先新建训练任务并采集样本。")
            return
        try:
            out = generate_dataset_yaml(
                self.project_root,
                self.current_task_dataset_root,
                out_path=self.current_task_dir / "dataset.yaml",
            )
        except Exception as e:
            messagebox.showerror("生成失败", str(e))
            return
        messagebox.showinfo("成功", f"已生成: {out}")

    def on_start_training(self) -> None:
        if self._training_proc is not None and self._training_proc.poll() is None:
            messagebox.showinfo("提示", "训练已在进行中。")
            return
        if self.current_task_dir is None:
            messagebox.showwarning("提示", "请先新建训练任务。")
            return
        data_yaml = self.current_task_dir / "dataset.yaml"
        if not data_yaml.is_file():
            messagebox.showwarning("提示", "请先点击「生成任务数据配置」。")
            return

        dataset_ok, check_msg = self._check_dataset_sufficient()
        if not dataset_ok:
            proceed = messagebox.askyesno(
                "⚠️ 训练数据不足",
                f"{check_msg}\n\n"
                f"❌ 数据量太少会导致训练出的模型无法识别任何物品！\n\n"
                f"是否仍要继续训练？（不推荐）"
            )
            if not proceed:
                return

        script = self.project_root / "scripts" / "train_yolo_template.py"
        run_name = f"run_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_project = self.current_task_dir / "runs" / "detect"
        self._training_best_path = run_project / run_name / "weights" / "best.pt"

        self.txt_train_log.insert(tk.END, f"\n—— 开始训练 {run_name} ——\n")
        self.txt_train_log.see(tk.END)
        self.btn_train.config(state=tk.DISABLED)
        self.btn_train_stop.config(state=tk.NORMAL)
        self.train_progress["mode"] = "indeterminate"
        self.train_progress.start(12)
        self.train_progress_label.config(text="初始化训练...")

        import time as _time
        self._train_start_time = _time.time()
        self._train_epoch_times = []
        self._train_last_epoch_time = None
        self._train_startup_warned = False

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        cmd = [
            sys.executable,
            "-u",
            str(script),
            "--data",
            str(data_yaml),
            "--project",
            str(run_project),
            "--name",
            run_name,
        ]
        env = dict(__import__('os').environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            self._training_proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=0,
                env=env,
                creationflags=creationflags,
            )
        except Exception as e:
            self.train_progress.stop()
            self.btn_train.config(state=tk.NORMAL)
            self.btn_train_stop.config(state=tk.DISABLED)
            messagebox.showerror("启动失败", str(e))
            return

        def reader():
            proc_local = self._training_proc
            try:
                if proc_local and proc_local.stdout:
                    while True:
                        line = proc_local.stdout.readline()
                        if not line:
                            break
                        self._training_log_queue.put(line)
            except Exception as e:
                self._training_log_queue.put(f"[错误] 日志读取异常: {e}\n")
            finally:
                self._training_log_queue.put("__TRAIN_IO_DONE__\n")

        threading.Thread(target=reader, daemon=True).start()
        self._poll_training_log()

    def _after_train_success(self) -> None:
        best = self._training_best_path
        if best is None or not best.is_file():
            messagebox.showwarning("训练结束", "训练结束，但未找到 best.pt，请打开任务目录检查。")
            return
        
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = self.models_dir / f"model_{stamp}.pt"
        
        try:
            shutil.copy2(best, dst)
            
            self.txt_train_log.insert(tk.END, f"\n✅ 模型已保存到: {dst}\n")
            self.txt_train_log.see(tk.END)
            
            self.var_model_path.set(dst.as_posix())
            self.on_apply_model_settings()
            
            self.refresh_model_list()
            
            if hasattr(self, 'cmb_models'):
                model_display_name = dst.name
                values = list(self.cmb_models["values"])
                if model_display_name in values:
                    self.var_model_pick.set(model_display_name)
            
            messagebox.showinfo(
                "🎉 训练完成", 
                f"模型已自动保存并加载!\n\n"
                f"📁 位置: {dst}\n\n"
                f"✨ 新模型已添加到「快速切换」列表\n"
                f"   可在实时识别页面的下拉框中选择\n\n"
                f"💡 提示: 无需手动复制文件"
            )
        except Exception as e:
            messagebox.showerror("保存失败", f"模型文件保存失败:\n{str(e)}")

    def _poll_training_log(self) -> None:
        io_done = False
        while True:
            try:
                line = self._training_log_queue.get_nowait()
            except queue.Empty:
                break
            if line.strip() == "__TRAIN_IO_DONE__":
                io_done = True
                continue
            self.txt_train_log.insert(tk.END, line)
            self.txt_train_log.see(tk.END)

            self._parse_training_progress(line)

        proc = self._training_proc
        if not io_done and proc is not None and proc.poll() is None:
            import time as _time
            elapsed = _time.time() - (self._train_start_time or 0)
            if elapsed > 120 and not getattr(self, '_train_startup_warned', False):
                log_text = self.txt_train_log.get("1.0", tk.END).strip()
                if len(log_text) < 200:
                    self.txt_train_log.insert(tk.END, f"\n⚠️ 训练启动已等待 {int(elapsed)} 秒，尚未收到输出...\n")
                    self.txt_train_log.insert(tk.END, "   这可能意味着训练进程卡住，可尝试「停止训练」后重新开始\n")
                    self.txt_train_log.see(tk.END)
                    self._train_startup_warned = True

        if io_done and proc is not None:
            code = proc.poll()
            if code is None:
                try:
                    proc.wait(timeout=5)
                    code = proc.returncode
                except subprocess.TimeoutExpired:
                    proc.kill()
                    code = -999
                    self.txt_train_log.insert(tk.END, "\n⚠️ 训练进程未正常退出，已强制终止\n")
            elif code is None:
                code = -1
            else:
                code = int(code)
            self.train_progress.stop()
            self.btn_train.config(state=tk.NORMAL)
            self.btn_train_stop.config(state=tk.DISABLED)
            self._training_proc = None

            if code == 0:
                self.train_progress["value"] = 100
                self.train_progress_label.config(text="训练完成")
                self.txt_train_log.insert(tk.END, f"\n—— ✅ 训练成功完成 ——\n")
                self.txt_train_log.see(tk.END)
                self._after_train_success()
            else:
                self.train_progress["value"] = 0
                self.train_progress_label.config(text="训练失败")
                self.txt_train_log.insert(tk.END, f"\n—— ❌ 训练异常结束 (退出码: {code}) ——\n")

                log_content = self.txt_train_log.get("1.0", tk.END).lower()
                error_help = ""
                if "amp" in log_content and ("cpu" in log_content or "not supported" in log_content):
                    error_help = (
                        "\n🔍 可能原因：CPU不支持AMP混合精度加速\n"
                        "   → 程序已自动修复此问题，请重新尝试训练\n"
                    )
                elif "cuda" in log_content and ("out of memory" in log_content or "oom" in log_content):
                    error_help = (
                        "\n🔍 可能原因：GPU显存不足\n"
                        "   → 尝试减小批次大小（config/train.yaml 中 batch 改为4或8）\n"
                    )
                elif "permission" in log_content or "denied" in log_content:
                    error_help = (
                        "\n🔍 可能原因：文件权限问题\n"
                        "   → 请检查是否有杀毒软件阻止了文件写入\n"
                    )
                elif "no space" in log_content or "disk" in log_content:
                    error_help = (
                        "\n🔍 可能原因：磁盘空间不足\n"
                        "   → 请清理磁盘空间后重试\n"
                    )

                if error_help:
                    self.txt_train_log.insert(tk.END, error_help)
                self.txt_train_log.see(tk.END)

                if code != 0:
                    messagebox.showerror(
                        "❌ 训练失败",
                        f"训练过程异常终止（退出码: {code}）\n\n"
                        f"请在上方「训练日志」中查看详细错误信息\n\n"
                        f"{error_help if error_help else '建议：查看日志中的错误详情，或重启程序后重试'}"
                    )
            return

        self._training_poll_after = self.root.after(200, self._poll_training_log)

    def _check_dataset_sufficient(self) -> tuple:
        """检查训练数据集是否足够，返回 (是否足够, 提示信息)"""
        if self.current_task_dataset_root is None:
            return False, "未找到数据集目录"

        train_img_dir = self.current_task_dataset_root / "images" / "train"
        val_img_dir = self.current_task_dataset_root / "images" / "val"
        train_lbl_dir = self.current_task_dataset_root / "labels" / "train"

        train_imgs = list(train_img_dir.glob("*.jpg")) + list(train_img_dir.glob("*.png"))
        val_imgs = list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png"))
        train_lbls = list(train_lbl_dir.glob("*.txt"))

        total_images = len(train_imgs) + len(val_imgs)

        if total_images == 0:
            return False, "📂 数据集中没有任何图片！\n请先使用「采集模式」采集训练样本。"

        if len(train_lbls) == 0:
            return False, f"📷 找到 {total_images} 张图片，但没有标注文件！\n请确保采集时正确框选了物品区域。"

        if len(train_lbls) < len(train_imgs):
            return False, f"⚠️ {len(train_imgs)} 张训练图片中，只有 {len(train_lbls)} 张有标注\n可能有 {len(train_imgs) - len(train_lbls)} 张图片缺少标注"

        unique_classes = set()
        for lbl_file in train_lbls:
            try:
                with open(lbl_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            unique_classes.add(int(parts[0]))
            except:
                pass

        num_classes = len(unique_classes)
        min_required = max(50, num_classes * 30)

        msg_parts = [
            f"📊 当前数据集统计：",
            f"   • 训练图片: {len(train_imgs)} 张",
            f"   • 验证图片: {len(val_imgs)} 张",
            f"   • 总计: {total_images} 张",
            f"   • 标注类别: {num_classes} 种",
            "",
        ]

        if total_images < 20:
            msg_parts.append(f"❌ 图片数量严重不足！（至少需要 {min_required} 张）")
            msg_parts.append(f"   建议：继续采集，每种物品至少拍 50-100 张不同角度的照片")
            return False, "\n".join(msg_parts)
        elif total_images < 50:
            msg_parts.append(f"⚠️ 图片数量偏少（推荐 {min_required}+ 张）")
            msg_parts.append(f"   训练效果可能不理想，建议采集更多样本")
            return False, "\n".join(msg_parts)
        else:
            msg_parts.append(f"✅ 数据量基本满足要求")
            return True, "\n".join(msg_parts)

    def _parse_training_progress(self, log_line: str):
        """解析训练日志并更新进度条"""
        import time as _time
        epoch_match = re.search(r'Epoch (\d+)/(\d+)', log_line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            total_epochs = int(epoch_match.group(2))
            progress = (current_epoch / total_epochs) * 100
            self.train_progress["mode"] = "determinate"
            self.train_progress["value"] = progress

            now = _time.time()
            if self._train_last_epoch_time is not None and current_epoch > 1:
                epoch_duration = now - self._train_last_epoch_time
                self._train_epoch_times.append(epoch_duration)
                if len(self._train_epoch_times) > 10:
                    self._train_epoch_times.pop(0)

            self._train_last_epoch_time = now

            if len(self._train_epoch_times) >= 3:
                avg_epoch_time = sum(self._train_epoch_times) / len(self._train_epoch_times)
                remaining_epochs = total_epochs - current_epoch
                estimated_remaining = avg_epoch_time * remaining_epochs

                elapsed = now - (self._train_start_time or now)
                total_estimated = elapsed + estimated_remaining

                def format_time(seconds):
                    if seconds < 60:
                        return f"{int(seconds)}秒"
                    elif seconds < 3600:
                        m = int(seconds // 60)
                        s = int(seconds % 60)
                        return f"{m}分{s}秒"
                    else:
                        h = int(seconds // 3600)
                        m = int((seconds % 3600) // 60)
                        return f"{h}小时{m}分钟"

                self.train_progress_label.config(
                    text=f"Epoch {current_epoch}/{total_epochs} ({progress:.1f}%) | "
                         f"⏱️ 剩余: {format_time(estimated_remaining)}"
                )
            else:
                self.train_progress_label.config(text=f"Epoch {current_epoch}/{total_epochs} ({progress:.1f}%)")

        loss_match = re.search(r'loss\s*([\d.]+)', log_line)
        if loss_match:
            loss_val = float(loss_match.group(1))
            current_text = self.train_progress_label.cget("text")
            if "Epoch" in current_text:
                self.train_progress_label.config(text=f"{current_text} | Loss: {loss_val:.4f}")

    def on_stop_training(self) -> None:
        proc = self._training_proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
        except Exception:
            pass
        self.txt_train_log.insert(tk.END, "\n—— 用户请求停止训练 ——\n")
        self.txt_train_log.see(tk.END)

    def on_open_runs_folder(self) -> None:
        if self.current_task_dir is not None:
            self._open_folder(self.current_task_dir)
        else:
            self._open_folder(self.project_root / "runs")

    def _open_folder(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as e:
            messagebox.showerror("无法打开文件夹", str(e))

    def _wire_mes_stub(self) -> None:
        self._mes.register(MesSignal.START, self._mes_on_start)
        self._mes.register(MesSignal.STOP, self._mes_on_stop)
        self._mes.register(MesSignal.RESET, self._mes_on_reset)

    def _mes_on_start(self) -> None:
        self.root.after(0, lambda: self.result_var.set("MES：启动信号"))

    def _mes_on_stop(self) -> None:
        self.root.after(0, self.on_close_camera)

    def _mes_on_reset(self) -> None:
        self.root.after(0, lambda: self.result_var.set("MES：复位信号"))

    def emit_mes_signal(self, signal: int) -> None:
        self._mes.emit(signal)

    def register_external_capture(self, cb) -> None:
        self._external_capture_cb = cb

    def on_scan_cameras(self) -> None:
        if self._scanning.is_set():
            return
        self._scanning.set()
        self.btn_scan.config(state=tk.DISABLED)
        self.result_var.set("正在检测摄像头，请稍候…")

        def work():
            try:
                found = enumerate_cameras(self._scan_max, self._cam_width, self._cam_height)
            except Exception as e:
                self.root.after(0, lambda err=str(e): self._on_scan_done([], err))
                return
            self.root.after(0, lambda f=found: self._on_scan_done(f, None))

        threading.Thread(target=work, daemon=True).start()

    def _on_scan_done(self, found: list[CameraProbeResult], err: Optional[str]) -> None:
        self._scanning.clear()
        self.btn_scan.config(state=tk.NORMAL)
        self._probed = list(found)
        if err:
            messagebox.showerror("检测失败", err)
            self.result_var.set("摄像头检测失败")
            return
        if not found:
            messagebox.showinfo("检测结果", f"在索引 0～{self._scan_max - 1} 范围内未发现可读设备。")
            self.result_var.set("未发现摄像头（可手动输入索引）")
            return
        labels = [p.label() for p in found]
        self.camera_combo["values"] = labels
        self.camera_var.set(labels[0])
        self.result_var.set(f"检测到 {len(found)} 个摄像头")

    def _start_preview(self) -> None:
        self._stop.clear()
        self._preview_thread = threading.Thread(
            target=run_preview_loop,
            args=(self.camera, self._on_frame, self._stop),
            daemon=True,
        )
        self._preview_thread.start()

    def _set_streaming_ui(self, streaming: bool) -> None:
        if streaming:
            self.btn_open.config(state=tk.DISABLED)
            self.btn_scan.config(state=tk.DISABLED)
            self.btn_snap.config(state=tk.NORMAL)
            self.btn_close.config(state=tk.NORMAL)
            self.btn_switch.config(state=tk.NORMAL)
            self.btn_collect_mode.config(state=tk.NORMAL)
            self._draw_indicator(self.cam_indicator, "green")
        else:
            self.btn_open.config(state=tk.NORMAL)
            self.btn_scan.config(state=tk.NORMAL)
            self.btn_snap.config(state=tk.DISABLED)
            self.btn_close.config(state=tk.DISABLED)
            self.btn_switch.config(state=tk.DISABLED)
            self.btn_collect_mode.config(state=tk.DISABLED)
            if self._collect_mode:
                self.on_toggle_collect_mode()
            self._draw_indicator(self.cam_indicator, "gray")

    def on_open_camera(self) -> None:
        try:
            idx = self._parse_device_index()
        except ValueError:
            messagebox.showwarning("提示", "请先选择一个摄像头设备\n\n💡 提示：点击「检测摄像头」按钮可以自动发现可用的摄像头")
            return
        self.camera.device_index = idx
        if not self.camera.open():
            friendly_msg = (
                "无法打开摄像头（索引 {}）\n\n"
                "可能的原因：\n"
                "• 摄像头被其他程序占用\n"
                "• 摄像头未正确连接\n"
                "• 驱动程序问题\n\n"
                "🔧 请尝试：\n"
                "1. 关闭其他使用摄像头的软件（如QQ、微信视频等）\n"
                "2. 重新插拔摄像头\n"
                "3. 点击「检测摄像头」重新扫描"
            ).format(idx)
            messagebox.showerror("摄像头打开失败", friendly_msg)
            return
        
        self._sync_inference_from_ui()
        if not self.engine.is_loaded:
            try:
                self.engine.set_weights_path(self._resolve_model_path(self.var_model_path.get()))
                fb = self.fallback if self.use_pretrained_fallback else None
                self.engine.load(fallback_pretrained=fb)
            except FileNotFoundError:
                # 模型文件不存在，但允许继续（用于预览）
                response = messagebox.askyesno(
                    "模型未找到",
                    "未找到模型文件，但您可以：\n\n"
                    "✅ 是 - 继续打开摄像头（仅预览，无法识别）\n"
                    "❌ 否 - 取消操作\n\n"
                    "💡 提示：您可以在「模型与训练」标签页中训练新模型"
                )
                if not response:
                    self.camera.release()
                    return
            except Exception as e:
                # 其他错误也允许继续
                response = messagebox.askyesno(
                    "模型加载警告",
                    f"模型加载遇到问题：\n{str(e)}\n\n"
                    "是否仍要打开摄像头？\n"
                    "(打开后只能预览画面，无法进行物品识别)"
                )
                if not response:
                    self.camera.release()
                    return
        
        self._start_preview()
        self._set_streaming_ui(True)
        model_name = Path(self.var_model_path.get()).name if self.engine.is_loaded else "基础模式/未加载"
        self.model_status_label.config(text=f"模型: {model_name}")
        
        # 友好提示
        if not self.engine.is_loaded:
            self.result_var.set("ℹ️ 当前为预览模式，拍照时将提示加载模型")

    def on_switch_camera(self) -> None:
        if self._preview_thread is None:
            return
        try:
            idx = self._parse_device_index()
        except ValueError:
            messagebox.showerror("错误", "无法解析摄像头选择。")
            return
        self._stop.set()
        if self._preview_thread:
            self._preview_thread.join(timeout=2.0)
        self._preview_thread = None
        self.camera.release()
        self.camera.device_index = idx
        if not self.camera.open():
            messagebox.showerror("错误", f"无法打开摄像头（索引 {idx}）。")
            self._set_streaming_ui(False)
            return
        self._start_preview()
        self._set_streaming_ui(True)
        self.result_var.set(f"已切换到摄像头索引 {idx}")

    def _draw_detections(self, frame, detections: List[Detection], numbered_labels: bool = False):
        """在画面上绘制检测框和标签（支持中文显示）
        
        Args:
            frame: 输入图像
            detections: 检测结果列表
            numbered_labels: 是否使用编号格式（如 "1 黄芪"），False则使用 "黄芪 95%" 格式
        """
        # 转换为PIL图像以支持中文绘制和统一绘图
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        # 尝试加载中文字体
        font = self._get_chinese_font()
        small_font = self._get_chinese_font(size=10)
        
        # 绘制坐标系（原点在左上角）
        self._draw_coordinate_system(draw, pil_img.size, small_font)
        
        for idx, det in enumerate(detections):
            if det.confidence < self._current_conf_threshold():
                continue

            x1, y1, x2, y2 = map(int, det.xyxy)
            color_rgb = self._get_class_color(det.class_index)
            
            # 绘制检测框（使用PIL）
            draw.rectangle([(x1, y1), (x2, y2)], outline=color_rgb, width=2)

            item = self.catalog.resolve(det.class_index)
            if numbered_labels:
                # 实时识别模式：显示物品名称 + 类别索引（从物品管理中获取）
                label = f"{item.name} {item.class_index}" if item else f"未知 {det.class_index}"
            else:
                # 普通模式：显示物品名称 + 置信度
                label = f"{item.name} {det.confidence:.0%}" if item else f"Class {det.class_index} {det.confidence:.0%}"

            # 使用PIL绘制中文标签
            # 获取文本尺寸
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            
            # 绘制标签背景
            label_y1 = max(0, y1 - th - 8)
            label_y2 = y1
            draw.rectangle([(x1, label_y1), (x1 + tw + 8, label_y2)], fill=color_rgb)
            
            # 绘制标签文字
            draw.text((x1 + 4, label_y1 + 2), label, fill=(255, 255, 255), font=font)
        
        # 转换回OpenCV图像
        annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        return annotated

    def _draw_coordinate_system(self, draw, img_size, font):
        """在图像上绘制坐标系（原点在左上角）"""
        w, h = img_size
        
        # 坐标轴颜色
        axis_color = (100, 200, 255)  # 浅蓝色
        text_color = (255, 255, 255)  # 白色
        grid_color = (60, 60, 80)     # 深灰色网格线
        
        # 绘制X轴（水平方向，从左到右）
        draw.line([(0, 0), (w, 0)], fill=axis_color, width=1)
        # 绘制Y轴（垂直方向，从上到下）
        draw.line([(0, 0), (0, h)], fill=axis_color, width=1)
        
        # 绘制坐标刻度（每100像素一个刻度）
        step = 100
        for x in range(step, w, step):
            draw.line([(x, 0), (x, 5)], fill=axis_color, width=1)
            draw.text((x + 2, 2), str(x), fill=text_color, font=font)
        
        for y in range(step, h, step):
            draw.line([(0, y), (5, y)], fill=axis_color, width=1)
            draw.text((2, y + 2), str(y), fill=text_color, font=font)
        
        # 绘制原点标记
        draw.text((4, 8), "(0,0)", fill=(255, 200, 100), font=font)

    def _get_chinese_font(self, size=16):
        """获取中文字体"""
        font_paths = [
            "C:/Windows/Fonts/msyh.ttc",  # 微软雅黑
            "C:/Windows/Fonts/simhei.ttf",  # 黑体
            "C:/Windows/Fonts/simsun.ttc",  # 宋体
            "C:/Windows/Fonts/arial.ttf",  # Arial（回退）
        ]
        
        for font_path in font_paths:
            if os.path.exists(font_path):
                try:
                    return ImageFont.truetype(font_path, size)
                except:
                    pass
        
        # 如果都找不到，使用默认字体
        return ImageFont.load_default()

    def _on_frame(self, frame) -> None:
        # ★ 关键修复：导入标注模式下不更新摄像头画面
        if self._import_label_mode:
            return

        self._frame_counter += 1
        self._last_frame_size = (frame.shape[1], frame.shape[0])

        def update():
            try:
                display_frame = frame
                self._realtime_detections = []  # 清空当前检测结果

                # 实时识别模式或实时检测叠加 - 每帧都绘制检测框（使用上次结果避免闪烁）
                if self.engine.is_loaded:
                    if self.var_realtime_mode.get() or self.var_realtime_detect.get():
                        # 在检测间隔帧运行新的检测
                        if self._frame_counter % self._detect_interval == 0:
                            try:
                                # 在全图上运行检测
                                dets = self.engine.predict(frame, conf_threshold=self._current_conf_threshold(), iou_threshold=self._current_iou_threshold())
                                
                                # 如果设置了ROI，只保留在ROI区域内的检测结果
                                if self._roi_rect is not None and dets:
                                    rx, ry, rw, rh = self._roi_rect
                                    ih, iw = frame.shape[:2]
                                    rx1 = max(0, min(rx, iw - 1))
                                    ry1 = max(0, min(ry, ih - 1))
                                    rx2 = max(0, min(rx + rw, iw))
                                    ry2 = max(0, min(ry + rh, ih))
                                    
                                    filtered = []
                                    for det in dets:
                                        dx1, dy1, dx2, dy2 = det.xyxy
                                        # 计算检测框与ROI的重叠区域
                                        ix1 = max(dx1, rx1)
                                        iy1 = max(dy1, ry1)
                                        ix2 = min(dx2, rx2)
                                        iy2 = min(dy2, ry2)
                                        # 如果有重叠，保留该检测结果
                                        if ix1 < ix2 and iy1 < iy2:
                                            filtered.append(det)
                                    dets = filtered
                                
                                self._realtime_detections = dets
                                self._last_detections = dets  # 保存到上次检测结果
                                
                            except Exception as e:
                                pass
                        
                        # 每帧都绘制检测框（使用最新或上次的检测结果）
                        dets_to_draw = self._realtime_detections if self._realtime_detections else self._last_detections
                        if dets_to_draw:
                            # 实时识别模式使用编号标签，普通实时检测使用置信度标签
                            use_numbered = self.var_realtime_mode.get()
                            display_frame = self._draw_detections(frame, dets_to_draw, numbered_labels=use_numbered)

                self._photo, self._frame_scale = _bgr_to_tk(display_frame)
                cw = self.video_canvas.winfo_width()
                ch = self.video_canvas.winfo_height()
                if cw > 1 and ch > 1:
                    pw, ph = self._photo.width(), self._photo.height()
                    base_scale = min(cw / pw, ch / ph) if pw > 0 and ph > 0 else 1.0
                    self._display_scale = base_scale
                    self.video_canvas.delete("all")
                    dx = int((cw - pw * self._display_scale) / 2)
                    dy = int((ch - ph * self._display_scale) / 2)
                    self.video_canvas.create_image(dx + pw // 2, dy + ph // 2, image=self._photo, anchor=tk.CENTER, tag="frame")
                    self._canvas_offset = (dx, dy)

                    if self._roi_rect is not None:
                        rx, ry, rw, rh = self._roi_rect
                        total_scale = self._display_scale * self._frame_scale
                        x1 = dx + rx * total_scale
                        y1 = dy + ry * total_scale
                        x2 = x1 + rw * total_scale
                        y2 = y1 + rh * total_scale
                        self.video_canvas.create_rectangle(
                            x1, y1, x2, y2,
                            outline="#00FF00", width=2, dash=(6, 3), tag="roi_overlay",
                        )
                        self.video_canvas.create_text(
                            x1, y1 - 8,
                            text=f"识别区域 {rw}x{rh}",
                            fill="#00FF00", font=("Microsoft YaHei", 9, "bold"),
                            anchor=tk.SW, tag="roi_label",
                        )

                fps_text = f"FPS: {int(30)}" if self._frame_counter % 30 == 0 else self.fps_label.cget("text")
                self.fps_label.config(text=fps_text)
            except tk.TclError:
                pass

        self.root.after(0, update)

    def _update_realtime_result(self, detections: List[Detection]):
        """更新实时识别模式的结果显示"""
        if not detections:
            return
        
        # 构建识别结果文本
        lines = [f"检测到 {len(detections)} 个目标："]
        for idx, det in enumerate(detections):
            item = self.catalog.resolve(det.class_index)
            name = item.name if item else f"Class {det.class_index}"
            conf = det.confidence
            lines.append(f"  {idx + 1}. {name} ({conf:.1%})")
        
        result_text = "\n".join(lines)
        self.result_var.set(result_text)

    def _on_realtime_mode_toggle(self):
        """实时识别模式启动/停止按钮回调"""
        if self.var_realtime_mode.get():
            # 停止实时识别模式
            self.var_realtime_mode.set(False)
            self.btn_realtime_mode.config(text="▶ 启动实时识别")
            self.result_var.set("实时识别模式已停止")
            self._detect_interval = 3  # 恢复正常检测频率
            self._realtime_detections = []
            self._last_detections = []
        else:
            # 启动实时识别模式
            if not self.engine.is_loaded:
                messagebox.showwarning(
                    "需要模型",
                    "实时识别模式需要加载识别模型\n\n"
                    "请先加载模型后再开启此功能。"
                )
                return
            
            self.var_realtime_mode.set(True)
            self.btn_realtime_mode.config(text="⏹ 停止实时识别")
            self.result_var.set("🔴 实时识别模式已启动\n正在检测中...")
            self._detect_interval = 5  # 实时模式下降低检测频率以提高性能

    # ========== ROI 识别区域绘制 ==========
    def _canvas_to_image(self, cx: int, cy: int) -> Tuple[int, int]:
        dx, dy = getattr(self, '_canvas_offset', (0, 0))
        total_scale = (self._display_scale * self._frame_scale) if self._display_scale > 0 else 1.0
        ix = max(0, int((cx - dx) / total_scale))
        iy = max(0, int((cy - dy) / total_scale))
        fw, fh = self._last_frame_size
        return min(ix, fw), min(iy, fh)

    def _on_canvas_press(self, event):
        if not self._roi_drawing:
            return
        self._roi_start = (event.x, event.y)
        if self._roi_temp_id is not None:
            try:
                self.video_canvas.delete(self._roi_temp_id)
            except Exception:
                pass
            self._roi_temp_id = None

    def _on_canvas_drag(self, event):
        if not self._roi_drawing or self._roi_start is None:
            return
        sx, sy = self._roi_start
        ex, ey = event.x, event.y
        if self._roi_temp_id is not None:
            try:
                self.video_canvas.delete(self._roi_temp_id)
            except Exception:
                pass
        self._roi_temp_id = self.video_canvas.create_rectangle(
            sx, sy, ex, ey,
            outline="#FFD700", width=2, dash=(4, 2), tag="roi_temp",
        )

    def _on_canvas_release(self, event):
        if not self._roi_drawing or self._roi_start is None:
            return
        sx, sy = self._roi_start
        ex, ey = event.x, event.y

        x1_img, y1_img = self._canvas_to_image(min(sx, ex), min(sy, ey))
        x2_img, y2_img = self._canvas_to_image(max(sx, ex), max(sy, ey))

        rw = x2_img - x1_img
        rh = y2_img - y1_img

        if rw < 20 or rh < 20:
            self.result_var.set("⚠️ 识别区域太小（至少 20x20），请重新绘制")
            if self._roi_temp_id is not None:
                try:
                    self.video_canvas.delete(self._roi_temp_id)
                except Exception:
                    pass
                self._roi_temp_id = None
            self._roi_start = None
            return

        self._roi_rect = (x1_img, y1_img, rw, rh)
        self._roi_start = None
        if self._roi_temp_id is not None:
            try:
                self.video_canvas.delete(self._roi_temp_id)
            except Exception:
                pass
            self._roi_temp_id = None

        self.btn_roi_clear.config(state=tk.NORMAL)
        self.lbl_roi_info.config(text=f"识别区域: ({x1_img}, {y1_img}) 大小 {rw}x{rh}", foreground="#00CC00")
        self.result_var.set(f"📐 已设置识别区域: {rw} x {rh} 像素 | 拍照识别将仅在此区域内检测")

    def _on_toggle_roi_mode(self):
        self._roi_drawing = not self._roi_drawing
        if self._roi_drawing:
            self.btn_roi_draw.config(text="完成绘制")
            self.video_canvas.config(cursor="crosshair")
            self.result_var.set("📐 请在画面上拖拽鼠标绘制识别矩形区域...")
            if self._last_frame_size[0] == 0:
                self.result_var.set("⚠️ 请先打开摄像头再绘制识别区域")
        else:
            self.btn_roi_draw.config(text="📐 绘制识别区域")
            self.video_canvas.config(cursor="")
            if self._roi_start is not None and self._roi_rect is None:
                self.result_var.set("已取消绘制模式")

    def _on_clear_roi(self):
        self._roi_rect = None
        self._roi_start = None
        if self._roi_temp_id is not None:
            try:
                self.video_canvas.delete(self._roi_temp_id)
            except Exception:
                pass
            self._roi_temp_id = None
        self.btn_roi_clear.config(state=tk.DISABLED)
        self.lbl_roi_info.config(text="未设置识别区域（全图识别）", foreground="gray")
        self.result_var.set("🗑️ 已清除识别区域，恢复为全图识别模式")
        self.lbl_cursor_pos.config(text="坐标: (---, ---)")

    def _on_canvas_motion(self, event):
        """鼠标移动事件：显示图像坐标系下的坐标"""
        if self._last_frame_size[0] == 0:
            return
        x_img, y_img = self._canvas_to_image(event.x, event.y)
        img_w, img_h = self._last_frame_size
        if 0 <= x_img <= img_w and 0 <= y_img <= img_h:
            self.lbl_cursor_pos.config(text=f"坐标: ({x_img}, {y_img})")
        else:
            self.lbl_cursor_pos.config(text="坐标: (---, ---)")

    def _on_canvas_resize(self, event):
        """Canvas大小改变时重绘ROI区域"""
        if self._roi_rect is None or self._photo is None:
            return
        cw = self.video_canvas.winfo_width()
        ch = self.video_canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        pw, ph = self._photo.width(), self._photo.height()
        base_scale = min(cw / pw, ch / ph) if pw > 0 and ph > 0 else 1.0
        self._display_scale = base_scale
        dx = int((cw - pw * self._display_scale) / 2)
        dy = int((ch - ph * self._display_scale) / 2)
        self._canvas_offset = (dx, dy)
        
        # 删除旧的ROI绘制
        self.video_canvas.delete("roi_overlay")
        # 重新绘制ROI（基于原始图像坐标，自动适应当前窗口大小）
        rx, ry, rw, rh = self._roi_rect
        total_scale = self._display_scale * self._frame_scale
        x1 = dx + rx * total_scale
        y1 = dy + ry * total_scale
        x2 = x1 + rw * total_scale
        y2 = y1 + rh * total_scale
        self.video_canvas.create_rectangle(
            x1, y1, x2, y2,
            outline="#00FF00", width=2, dash=(6, 3), tag="roi_overlay",
        )
        self.video_canvas.create_text(
            x1, y1 - 8,
            text=f"识别区域 ({rw}x{rh})",
            fill="#00FF00", anchor=tk.SW, font=("Arial", 9), tag="roi_overlay",
        )
        
        # 更新ROI信息显示
        self.lbl_roi_info.config(text=f"识别区域: ({rx}, {ry}) 大小 {rw}x{rh}", foreground="#00CC00")

    def on_close_camera(self) -> None:
        self._stop.set()
        if self._preview_thread:
            self._preview_thread.join(timeout=2.0)
        self._preview_thread = None
        self.camera.release()
        self._set_streaming_ui(False)
        self.fps_label.config(text="FPS: --")

    def on_capture(self) -> None:
        path = self.camera.save_snapshot(self.capture_dir)
        if path is None:
            messagebox.showwarning(
                "无法拍照",
                "摄像头画面尚未就绪\n\n"
                "💡 请稍等几秒钟，等画面稳定后再试\n\n"
                "如果长时间不行：\n• 检查摄像头是否正常工作\n• 尝试关闭后重新打开摄像头"
            )
            return
        self._last_capture_path = path
        img = cv2.imread(str(path))
        if img is None:
            messagebox.showerror(
                "图片读取失败",
                "拍照成功但无法读取图片文件\n\n"
                "这可能是一个临时问题，请重试"
            )
            return
        
        # 检查模型是否已加载
        if not self.engine.is_loaded:
            response = messagebox.askyesno(
                "需要模型",
                "当前未加载识别模型，无法进行物品识别\n\n"
                "您可以选择：\n\n"
                "✅ 是 - 仅保存照片（不识别）\n"
                "❌ 否 - 取消操作\n\n"
                "💡 提示：要使用识别功能，请先在「模型与训练」标签页中配置或训练模型"
            )
            if response:
                quality = self._analyze_image_quality(img)
                overall = quality.get("_overall", {})
                self.result_var.set(f"📸 已保存照片: {path.name} | 质量: {overall.get('status', '?')} ({overall.get('score', 0):.0%})")
                return
            else:
                return

        # ROI 区域检测：始终在全图上运行 YOLO（全图检测效果稳定可靠），
        # 若设置了 ROI 则仅保留检测中心点落在 ROI 区域内的结果
        detect_img = img
        if self._roi_rect is not None:
            rx, ry, rw, rh = self._roi_rect
            ih, iw = img.shape[:2]
            rx1 = max(0, min(rx, iw - 1))
            ry1 = max(0, min(ry, ih - 1))
            rx2 = max(0, min(rx + rw, iw))
            ry2 = max(0, min(ry + rh, ih))
            if rx2 > rx1 and ry2 > ry1:
                self.result_var.set(f"📸 已拍照 | 正在识别区域 ({rw}x{rh}) 内检测...")

        quality = self._analyze_image_quality(detect_img)
        try:
            dets = self.engine.predict(detect_img, conf_threshold=self._current_conf_threshold(), iou_threshold=self._current_iou_threshold())
        except Exception as e:
            error_msg = str(e)
            friendly_msg = (
                f"识别过程出错\n\n"
                f"错误信息：{error_msg}\n\n"
                f"可能的原因：\n"
                f"• 模型文件损坏或不兼容\n"
                f"• 图片格式异常\n\n"
                f"建议：\n"
                f"1. 尝试重新加载或更换模型\n"
                f"2. 检查图片是否正常保存到 {self.capture_dir}"
            )
            messagebox.showerror("识别失败", friendly_msg)
            return

        # 若设置了 ROI，仅保留与 ROI 区域有重叠的检测结果（而非要求中心点严格在ROI内）
        if self._roi_rect is not None and dets:
            rx, ry, rw, rh = self._roi_rect
            ih, iw = img.shape[:2]
            rx1 = max(0, min(rx, iw - 1))
            ry1 = max(0, min(ry, ih - 1))
            rx2 = max(0, min(rx + rw, iw))
            ry2 = max(0, min(ry + rh, ih))
            filtered = []
            for det in dets:
                dx1, dy1, dx2, dy2 = det.xyxy
                ix1 = max(dx1, rx1)
                iy1 = max(dy1, ry1)
                ix2 = min(dx2, rx2)
                iy2 = min(dy2, ry2)
                if ix1 < ix2 and iy1 < iy2:
                    filtered.append(det)
            dets = filtered

        outcome = pick_best_detection(dets, self._current_conf_threshold(), self.catalog)

        if outcome.kind == "success" and dets:
            best_det = outcome.detection
            roi = best_det.xyxy
            quality = self._analyze_image_quality(img, roi=roi)
        else:
            quality = self._analyze_image_quality(img)

        self._last_image_quality = quality

        self._apply_outcome(outcome, dets)

    def _apply_outcome(self, outcome: RecognitionOutcome, detections: List[Detection] = None) -> None:
        self.result_var.set(outcome.display_text)

        timestamp = dt.datetime.now().strftime("%H:%M:%S")

        # Modbus连拍模式下跳过质量检测弹窗
        if not self._modbus_burst_mode:
            quality = getattr(self, '_last_image_quality', None)
            has_target = outcome.kind == "success" and detections
            if quality and outcome.kind != "empty":
                overall = quality.get("_overall", {})
                q_text = f" | 质量: {overall.get('status', '?')} ({overall.get('score', 0):.0%})"
                self.result_var.set(outcome.display_text + q_text)
                self._show_quality_popup("识别照片", self._format_quality_text(quality, has_target=has_target))

        if outcome.kind == "success":
            record = {
                "time": timestamp,
                "id": str(outcome.item.id),
                "name": outcome.item.name,
                "type": outcome.item.order_type,
                "confidence": f"{outcome.detection.confidence:.1%}",
                "result": outcome.display_text
            }
            self._history_records.insert(0, record)
            self.history_tree.insert("", 0, values=(
                record["time"],
                record["id"],
                record["name"],
                record["type"],
                record["confidence"],
                record["result"]
            ))
        elif outcome.kind in ["empty", "low_conf"]:
            record = {
                "time": timestamp,
                "id": "-",
                "name": outcome.display_text,
                "type": "-",
                "confidence": "-",
                "result": outcome.display_text
            }
            self._history_records.insert(0, record)
            self.history_tree.insert("", 0, values=(
                record["time"],
                record["id"],
                record["name"],
                record["type"],
                record["confidence"],
                record["result"]
            ))

        # 更新统计信息
        self._update_stats()

        # 同步结果到 Modbus 和 Web API
        self.sync_result_to_apis(outcome)

        if outcome.kind == "unmapped":
            messagebox.showwarning("配置", outcome.display_text)

    def _show_quality_popup(self, title: str, quality_text: str):
        """显示质量检测弹窗（自动替换上一次的弹窗）"""
        if self._quality_popup is not None and self._quality_popup.winfo_exists():
            try:
                self._quality_popup.destroy()
            except Exception:
                pass

        popup = tk.Toplevel(self.root)
        popup.title(f"Quality Check - {title}")
        popup.geometry("380x280")
        popup.transient(self.root)
        popup.resizable(False, False)

        frame = ttk.Frame(popup, padding=15)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text=quality_text, font=("Microsoft YaHei UI", 10), justify=tk.LEFT).pack(anchor=tk.W, pady=10)

        tips_frame = ttk.LabelFrame(frame, text="Tips", padding=8)
        tips_frame.pack(fill=tk.X, pady=(10, 0))

        tips_text = (
            "- Brightness: moderate is best, avoid too dark or bright\n"
            "- Contrast: clear distinction between object and background\n"
            "- Sharpness: image should be sharp with clear edges\n"
            "- Target size: object should occupy 8%-50% of the frame\n\n"
            "! Poor quality photos will affect training results!"
        )
        ttk.Label(tips_frame, text=tips_text, font=("Microsoft YaHei UI", 9), foreground="gray", justify=tk.LEFT).pack(anchor=tk.W)

        ttk.Button(frame, text="OK", command=popup.destroy, width=12).pack(pady=(15, 5))

        self._quality_popup = popup

    def _update_stats(self):
        """更新识别统计信息"""
        total = len(self._history_records)
        success = sum(1 for r in self._history_records if r.get("id") != "-")
        empty = sum(1 for r in self._history_records if r.get("name") in ["传送带无物品", "未检测到有效目标"])

        if hasattr(self, 'stats_total_label'):
            self.stats_total_label.config(text=f"总识别次数: {total}")
            self.stats_success_label.config(text=f"成功识别: {success}")
            self.stats_empty_label.config(text=f"空传送带/低置信度: {total - success}")

    def _show_detection_detail(self):
        """显示检测结果详情"""
        if not self._last_capture_path or not self._last_capture_path.exists():
            messagebox.showinfo("提示", "暂无检测结果可查看")
            return

        selected = self.history_tree.selection()
        if not selected and self._history_records:
            values = self.history_tree.item(self.history_tree.get_children()[0])["values"]
        elif selected:
            values = self.history_tree.item(selected[0])["values"]
        else:
            return

        detail_win = tk.Toplevel(self.root)
        detail_win.title("检测结果分析")
        detail_win.geometry("900x600")

        left_frame = ttk.LabelFrame(detail_win, text="原始图像", padding=8)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)

        img = Image.open(self._last_capture_path)
        img.thumbnail((500, 380))
        photo = ImageTk.PhotoImage(img)
        ttk.Label(left_frame, image=photo).pack()
        left_frame.image = photo

        right_frame = ttk.LabelFrame(detail_win, text="检测结果详情", padding=8)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)

        ttk.Label(right_frame, text=f"时间: {values[0]}", font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=4)
        ttk.Label(right_frame, text=f"编号: {values[1]}", font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=4)
        ttk.Label(right_frame, text=f"物品: {values[2]}", font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=4)
        ttk.Label(right_frame, text=f"分类: {values[3]}", font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=4)
        ttk.Label(right_frame, text=f"置信度: {values[4]}", font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=4)
        ttk.Separator(right_frame, orient="horizontal").pack(fill=tk.X, pady=8)
        ttk.Label(right_frame, text=f"结果: {values[5]}", font=("Microsoft YaHei UI", 11, "bold"), foreground="blue").pack(anchor="w", pady=4)

        ttk.Separator(right_frame, orient="horizontal").pack(fill=tk.X, pady=8)
        ttk.Button(right_frame, text="关闭", command=detail_win.destroy).pack(pady=10)

    def _export_history_csv(self):
        """导出历史记录为CSV"""
        if not self._history_records:
            messagebox.showinfo("提示", "暂无历史记录可导出")
            return

        path = filedialog.asksaveasfilename(
            title="导出历史记录",
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")],
            initialfile=f"recognition_history_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        if not path:
            return

        try:
            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=["time", "id", "name", "type", "confidence", "result"])
                writer.writeheader()
                writer.writerows(self._history_records)
            messagebox.showinfo("成功", f"已导出 {len(self._history_records)} 条记录到:\n{path}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def _clear_history(self):
        """清空历史记录"""
        if not self._history_records:
            return
        if not messagebox.askyesno("确认清空", f"确定要清空 {len(self._history_records)} 条历史记录吗？"):
            return
        self._history_records.clear()
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        messagebox.showinfo("成功", "历史记录已清空")

    def _bind_shortcuts(self):
        """绑定键盘快捷键（使用 bind_all 确保优先级最高）"""
        # ★ 使用 bind_all 而不是 bind，确保全局快捷键优先于按钮默认行为
        self.root.bind_all("<space>", self._on_global_space)
        self.root.bind_all("<Escape>", self._on_global_esc)
        self.root.bind_all("<Control-Return>", lambda e: self.on_toggle_collect_mode())
        self.root.bind_all("<Control-s>", lambda e: self.on_save_user_settings())
        self.root.bind_all("<Control-n>", lambda e: self.on_create_training_task())
        self.root.bind_all("<F1>", lambda e: self._show_help_dialog())

        # 方向键处理（支持采集模式和导入标注模式）
        self.root.bind_all("<Up>", self._on_global_up)
        self.root.bind_all("<Down>", self._on_global_down)
        self.root.bind_all("<Left>", self._on_global_left)
        self.root.bind_all("<Right>", self._on_global_right)

        # ★ 确保 root 窗口可以接收键盘焦点
        self.root.focus_set()
        print("[DEBUG] 快捷键绑定完成，root 窗口已设置焦点")

    def _on_global_space(self, event=None):
        """全局空格键处理（阻止传播到按钮）"""
        print(f"[DEBUG] 空格键被按下! import_mode={self._import_label_mode}, collect_mode={self._collect_mode}")
        self._handle_space_key()
        return "break"  # ★ 关键：阻止事件继续传播

    def _on_global_esc(self, event=None):
        """全局ESC键处理（阻止传播到按钮）"""
        self._handle_esc_key()
        return "break"

    def _on_global_left(self, event=None):
        """全局左方向键处理"""
        self._handle_direction_key("left")
        return "break"

    def _on_global_right(self, event=None):
        """全局右方向键处理"""
        self._handle_direction_key("right")
        return "break"

    def _on_global_up(self, event=None):
        """全局上方向键处理"""
        self._handle_direction_key("up")
        return "break"

    def _on_global_down(self, event=None):
        """全局下方向键处理"""
        self._handle_direction_key("down")
        return "break"

    def _handle_direction_key(self, direction: str):
        """统一处理方向键"""
        # ★ 导入标注模式优先
        if self._import_label_mode:
            if direction == "left":
                self._prev_import_image()
            elif direction == "right":
                self._next_import_image()
            elif direction in ("up", "down"):
                # 上下键切换物品类型
                delta = -1 if direction == "up" else 1
                self._switch_collect_item(delta)
            return

        # 原有采集模式逻辑
        if direction in ("left", "right", "up", "down"):
            self._switch_collect_item(-1 if direction in ("left", "up") else 1)

    def _handle_space_key(self):
        """处理空格键"""
        print(f"[DEBUG] _handle_space_key 被调用")
        # ★ 导入标注模式优先：触发框选
        if self._import_label_mode:
            print(f"[DEBUG] 执行导入标注框选")
            self._label_current_import_image()
            return

        if self._collect_mode:
            print(f"[DEBUG] 执行采集模式拍照")
            self._collect_mode_capture()
        elif self.btn_snap["state"] == "normal":
            print(f"[DEBUG] 执行普通拍照")
            self.on_capture()
        else:
            print(f"[DEBUG] 按钮状态: {self.btn_snap['state']}, 无法拍照")

    def _handle_esc_key(self):
        """处理ESC键"""
        # ★ 导入标注模式优先：退出标注模式
        if self._import_label_mode:
            self._exit_import_label_mode()
            return

        if self._collect_mode:
            self.on_toggle_collect_mode()
        elif self.btn_close["state"] == "normal":
            self.on_close_camera()

    def _switch_collect_item(self, direction: int):
        """切换物品种类（direction: -1=上一个, 1=下一个）"""
        # ★ 导入标注模式下也支持切换物品类型
        if self._import_label_mode:
            values = list(self.cmb_collect_item["values"])
            if not values:
                return
            current = self.var_collect_item.get()
            try:
                current_idx = values.index(current)
            except ValueError:
                current_idx = 0
            new_idx = (current_idx + direction) % len(values)
            self.var_collect_item.set(values[new_idx])
            self._update_import_status_display()
            return

        if not self._collect_mode:
            return
        values = list(self.cmb_collect_item["values"])
        if not values or len(values) <= 1:
            return
        current = self.var_collect_item.get()
        try:
            idx = values.index(current)
        except ValueError:
            idx = 0
        new_idx = (idx + direction) % len(values)
        self.var_collect_item.set(values[new_idx])
        item_name = values[new_idx].split("|")[-1].strip()
        self.result_var.set(f"✅ 已切换到: {item_name} (按Space拍照)")
        self.status_label.config(text=f"采集模式 | 当前物品: {item_name}")

    def _on_collect_item_changed(self, event=None):
        """采集模式下物品选择变化时的回调"""
        if not self._collect_mode:
            return
        raw = (self.var_collect_item.get() or "").strip()
        if raw:
            item_name = raw.split("|")[-1].strip()
            self.result_var.set(f"✅ 已切换到: {item_name} (按Space拍照)")
            self.status_label.config(text=f"采集模式 | 当前物品: {item_name}")

    def _show_burst_preview_window(self):
        """显示连拍图像预览窗口（查看最近5帧的图像和识别结果）"""
        # 如果窗口已存在，则激活它
        if self._burst_preview_window and tk.Toplevel.winfo_exists(self._burst_preview_window):
            self._burst_preview_window.lift()
            self._burst_preview_window.focus_force()
            return

        # 创建新窗口
        preview_win = tk.Toplevel(self.root)
        preview_win.title("📷 连拍结果预览 - 最近5帧图像")
        preview_win.geometry("1200x700")
        preview_win.transient(self.root)
        preview_win.protocol("WM_DELETE_WINDOW", lambda: self._close_burst_preview_window())

        # 保存窗口引用
        self._burst_preview_window = preview_win

        # 创建主框架
        main_frame = ttk.Frame(preview_win, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 标题区域
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(title_frame, text="📊 Modbus 连拍结果预览", font=("Arial", 16, "bold")).pack(side=tk.LEFT)
        ttk.Label(title_frame, text=f"（仅保留最近一次连拍的 {self._modbus_burst_count} 帧图像）",
                  foreground="gray").pack(side=tk.LEFT, padx=(10, 0))

        # 统计信息
        stats_frame = ttk.LabelFrame(main_frame, text="📈 连拍统计", padding="10")
        stats_frame.pack(fill=tk.X, pady=(0, 10))

        if not self._burst_preview_images:
            ttk.Label(stats_frame, text="⚠️ 暂无连拍记录，请先触发一次连拍操作",
                      font=("Arial", 12), foreground="orange").pack()
        else:
            results = [img_data["item_id"] for img_data in self._burst_preview_images]
            best_id = max(set(results), key=results.count) if results else 0
            best_item = self.catalog.resolve(best_id) if best_id > 0 else None
            best_name = best_item.name if best_item else "无"

            stats_text = f"""连拍次数：{len(self._burst_preview_images)} 帧 | 投票结果：{results}
最优物品ID：{best_id} ({best_name}) | 出现次数：{results.count(best_id)} 次"""

            ttk.Label(stats_frame, text=stats_text, font=("Arial", 11)).pack()

        # 图像显示区域（使用网格布局）
        images_frame = ttk.LabelFrame(main_frame, text="🖼️ 图像详情（点击放大查看）", padding="10")
        images_frame.pack(fill=tk.BOTH, expand=True)

        if not self._burst_preview_images:
            ttk.Label(images_frame, text="暂无图像数据", font=("Arial", 14),
                      foreground="gray").pack(expand=True)
        else:
            # 创建2行3列的网格布局（最多5张图）
            for idx, img_data in enumerate(self._burst_preview_images):
                row = idx // 3
                col = idx % 3

                # 单个图像卡片
                card_frame = ttk.LabelFrame(images_frame, text=f"第 {idx + 1} 帧", padding="5")
                card_frame.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")

                # 配置网格权重
                images_frame.columnconfigure(col, weight=1)
                images_frame.rowconfigure(row, weight=1)

                # 时间戳
                timestamp = img_data.get("timestamp", "未知")
                ttk.Label(card_frame, text=f"⏰ {timestamp}",
                          font=("Arial", 9), foreground="gray").pack(anchor="w")

                # 图像显示
                img = img_data.get("image")
                if img is not None:
                    # 缩放图像以适应显示
                    from PIL import Image, ImageTk
                    display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(display_img)

                    # 计算缩放比例（最大300x225）
                    max_width, max_height = 300, 225
                    w, h = pil_image.size
                    scale = min(max_width / w, max_height / h)
                    new_w, new_h = int(w * scale), int(h * scale)
                    pil_image = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)

                    photo = ImageTk.PhotoImage(image=pil_image)

                    # 显示图像
                    img_label = ttk.Label(card_frame, image=photo)
                    img_label.image = photo  # 防止垃圾回收
                    img_label.pack(pady=5)

                    # 绑定点击事件以放大查看
                    img_label.bind("<Button-1>", lambda e, i=img: self._show_enlarged_burst_image(i))
                else:
                    # 无图像时显示占位符
                    placeholder = tk.Canvas(card_frame, width=300, height=225, bg="#f0f0f0")
                    placeholder.pack(pady=5)
                    placeholder.create_text(150, 112, text="❌ 图像不可用",
                                          font=("Arial", 12), fill="red")

                # 识别结果
                item_name = img_data.get("item_name", "未知")
                item_id = img_data.get("item_id", 0)
                confidence = img_data.get("confidence", 0)

                result_color = "green" if item_id > 0 else ("orange" if item_name != "拍照失败" else "red")

                result_text = f"🎯 {item_name}"
                if item_id > 0 and confidence > 0:
                    result_text += f" (ID={item_id}, 置信度:{confidence:.0%})"

                ttk.Label(card_frame, text=result_text,
                          font=("Arial", 10, "bold"), foreground=result_color).pack(anchor="w")

        # 底部按钮
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(btn_frame, text="🔄 刷新", command=self._refresh_burst_preview).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="🗑️ 清空记录", command=self._clear_burst_preview).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="❌ 关闭", command=lambda: self._close_burst_preview_window()).pack(side=tk.RIGHT, padx=5)

    def _show_enlarged_burst_image(self, img_array):
        """放大显示单张连拍图像"""
        enlarg_win = tk.Toplevel(self._burst_preview_window)
        enlarg_win.title("🔍 图像放大查看")
        enlarg_win.geometry("800x600")

        # 转换并显示图像
        from PIL import Image, ImageTk
        rgb_img = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_img)

        # 缩放到适合窗口大小
        max_w, max_h = 780, 560
        w, h = pil_image.size
        scale = min(max_w / w, max_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        pil_image = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        photo = ImageTk.PhotoImage(image=pil_image)

        label = ttk.Label(enlarg_win, image=photo)
        label.image = photo
        label.pack(expand=True, pady=10)

        ttk.Button(enlarg_win, text="关闭", command=enlarg_win.destroy).pack(pady=10)

    def _refresh_burst_preview(self):
        """刷新预览窗口内容"""
        if self._burst_preview_window:
            self._burst_preview_window.destroy()
            self._burst_preview_window = None
        self._show_burst_preview_window()

    def _clear_burst_preview(self):
        """清空连拍预览数据"""
        if messagebox.askyesno("确认清空", "确定要清空所有连拍预览数据吗？"):
            self._burst_preview_images.clear()
            print("[连拍预览] 已清空所有连拍预览数据")
            if self._burst_preview_window:
                self._refresh_burst_preview()

    def _close_burst_preview_window(self):
        """关闭预览窗口"""
        if self._burst_preview_window:
            try:
                self._burst_preview_window.destroy()
            except Exception:
                pass
            self._burst_preview_window = None

    def _show_help_dialog(self):
        """显示帮助对话框"""
        help_win = tk.Toplevel(self.root)
        help_win.title("快捷键帮助")
        help_win.geometry("450x350")
        help_win.transient(self.root)

        shortcuts = [
            ("Space", "拍照识别 / 采集模式下拍照"),
            ("ESC", "关闭摄像头 / 退出采集模式"),
            ("Ctrl+Enter", "进入/退出采集模式"),
            ("↑/↓/←/→", "采集模式下切换物品种类"),
            ("Ctrl+S", "保存用户配置"),
            ("Ctrl+N", "新建训练任务"),
            ("F1", "显示此帮助"),
            ("鼠标拖拽", "绘制模式下框选识别区域（ROI）"),
        ]

        ttk.Label(help_win, text="⌨️ 键盘快捷键", font=("Microsoft YaHei UI", 12, "bold")).pack(pady=12)

        for key, desc in shortcuts:
            frame = ttk.Frame(help_win)
            frame.pack(fill=tk.X, padx=20, pady=3)
            ttk.Label(frame, text=key, font=("Consolas", 11, "bold"), width=15).pack(side=tk.LEFT)
            ttk.Label(frame, text=desc).pack(side=tk.LEFT, padx=10)

        ttk.Button(help_win, text="关闭", command=help_win.destroy).pack(pady=20)

    def on_close(self) -> None:
        # 退出前先立即捕获当前设置值（在UI销毁之前）
        modbus_settings_to_save = None
        try:
            if hasattr(self, 'var_mb_host') and hasattr(self, 'var_mb_port'):
                host_val = self.var_mb_host.get().strip() or "127.0.0.1"
                port_str = self.var_mb_port.get().strip() or "502"
                port_val = int(port_str) if port_str.isdigit() else 502
                enabled_val = bool(self.var_modbus_enabled.get()) if hasattr(self, 'var_modbus_enabled') else False

                modbus_settings_to_save = {
                    "host": host_val,
                    "port": port_val,
                    "enabled": enabled_val
                }

                print(f"[保存] 即将保存Modbus配置: {host_val}:{port_val}")
        except Exception as capture_err:
            print(f"[警告] 捕获Modbus配置失败: {capture_err}")

        # 使用后台线程保存（不阻塞UI关闭）
        import threading
        if modbus_settings_to_save:
            save_thread = threading.Thread(
                target=self._background_save_modbus,
                args=(modbus_settings_to_save,),
                daemon=True
            )
            save_thread.start()
            # 给一点时间让保存开始（但不阻塞）
            save_thread.join(timeout=0.2)

        if self._training_poll_after is not None:
            try:
                self.root.after_cancel(self._training_poll_after)
            except tk.TclError:
                pass
            self._training_poll_after = None
        self.on_stop_training()
        self.on_close_camera()
        self.root.destroy()

    def _background_save_modbus(self, settings: dict) -> None:
        """后台保存Modbus配置（不依赖UI组件）"""
        try:
            user_path = self.project_root / "config" / "user_settings.yaml"

            # 只有当文件已存在时才更新
            if not user_path.is_file():
                return

            existing = yaml.safe_load(user_path.read_text(encoding="utf-8")) or {}
            if not isinstance(existing, dict):
                existing = {}

            # 直接使用传入的settings，不再从UI获取
            existing["modbus"] = settings

            # 静默保存
            save_yaml(user_path, existing)
            print(f"[保存] ✅ 已自动保存Modbus配置: {settings['host']}:{settings['port']}")

        except Exception as e:
            # 保存失败不应影响程序退出
            print(f"[警告] 自动保存Modbus配置失败（已忽略）: {e}")


def run_app(project_root: Path) -> None:
    root = tk.Tk()
    ConveyorVisionApp(root, project_root)
    root.mainloop()

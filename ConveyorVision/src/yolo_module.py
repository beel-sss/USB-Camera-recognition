"""YOLOv8 推理封装；类别与 config/items.yaml 中 class_index 对齐。"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from .config_loader import ItemsCatalog

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    class_index: int
    confidence: float
    xyxy: Tuple[float, float, float, float]


def _unbind_model_path(model_path: Path) -> Path:
    """
    解绑模型文件中的训练路径依赖

    YOLO的.pt文件内部保存了训练时的绝对路径（如dataset.yaml），
    当文件被复制到新位置时，这些旧路径可能导致问题。

    此函数会：
    1. 加载原始checkpoint
    2. 清除train_args中的路径字段（data, project, name）
    3. 保存为临时文件并返回新路径

    Args:
        model_path: 原始模型文件路径

    Returns:
        解绑后的模型文件路径（临时文件）
    """
    try:
        ckpt = torch.load(str(model_path), map_location='cpu', weights_only=False)

        modified = False
        if 'model' in ckpt:
            model = ckpt['model']

            # 处理ultralytics模型对象
            if hasattr(model, 'train_args') and model.train_args:
                original_data = model.train_args.get('data', None)
                if original_data:
                    # 清除路径绑定
                    for key in ['data', 'project', 'name']:
                        if key in model.train_args:
                            del model.train_args[key]
                    modified = True
                    logger.info(f"✓ 已解绑模型训练路径: {original_data}")

            # 处理字典格式
            elif isinstance(model, dict) and 'train_args' in model:
                original_data = model['train_args'].get('data', None)
                if original_data:
                    for key in ['data', 'project', 'name']:
                        if key in model['train_args']:
                            del model['train_args'][key]
                    modified = True
                    logger.info(f"✓ 已解绑模型训练路径: {original_data}")

        if modified:
            # 创建临时文件保存解绑后的模型
            import tempfile
            temp_fd, temp_path = tempfile.mkstemp(suffix='.pt', prefix='unbound_')
            import os
            os.close(temp_fd)
            temp_path = Path(temp_path)

            torch.save(ckpt, str(temp_path))
            logger.info(f"✓ 已创建解绑后的临时模型: {temp_path.name}")
            return temp_path

        return model_path

    except Exception as e:
        logger.warning(f"解绑模型路径失败（将使用原文件）: {e}")
        return model_path


class YoloEngine:
    def __init__(self, model_path: Path, catalog: ItemsCatalog):
        self.model_path = Path(model_path)
        self.catalog = catalog
        self._model = None
        self._unbound_model_path: Optional[Path] = None  # 跟踪解绑后的临时文件
        self._current_model_hash: Optional[int] = None   # 追踪当前加载的模型

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def set_weights_path(self, path: Path) -> None:
        """设置新的权重文件路径"""
        new_path = Path(path)
        old_path_name = self.model_path.name if self.model_path else "None"
        new_path_name = new_path.name

        # 始终更新路径并准备重新加载
        if new_path.resolve() != self.model_path.resolve():
            logger.info(f"🔄 切换模型: {old_path_name} → {new_path_name}")
            # 完全卸载当前模型（释放GPU内存）
            self._full_unload()

        # 更新路径
        self.model_path = new_path

    def unload(self) -> None:
        """卸载模型（公开接口）"""
        self._full_unload()

    def _full_unload(self) -> None:
        """完全卸载模型并释放所有资源"""
        if self._model is not None:
            logger.debug(f"完全卸载模型: {self.model_path.name}")

            try:
                # 1. 清除模型对象的引用
                if hasattr(self._model, 'model'):
                    delattr(self._model, 'model')

                # 2. 如果模型在GPU上，先移到CPU再删除
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

            except Exception as e:
                logger.warning(f"清理模型资源时出错: {e}")
            finally:
                # 3. 删除模型引用
                self._model = None
                self._current_model_hash = None

        # 4. 清理临时文件
        self._cleanup_unbound_model()

        # 5. 强制垃圾回收
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _cleanup_unbound_model(self) -> None:
        """清理解绑时创建的临时文件"""
        if self._unbound_model_path and self._unbound_model_path.exists():
            try:
                self._unbound_model_path.unlink()
                logger.debug(f"已清理临时模型文件: {self._unbound_model_path.name}")
            except Exception as e:
                logger.warning(f"清理临时文件失败: {e}")
            finally:
                self._unbound_model_path = None

    def load(self, fallback_pretrained: Optional[str] = None) -> None:
        """
        加载YOLO模型（自动解绑路径依赖）

        Args:
            fallback_pretrained: 当自定义模型不存在时使用的预训练模型
        """
        path = self.model_path.resolve()
        fb = (fallback_pretrained or "").strip()

        if path.is_file():
            try:
                # 自动解绑模型路径
                actual_path = _unbind_model_path(path)
                self._unbound_model_path = actual_path if actual_path != path else None

                # 记录日志
                logger.info(f"📂 加载模型: {path.name}")
                if self._unbound_model_path:
                    logger.info(f"   使用解绑后的临时文件: {self._unbound_model_path.name}")

                # 如果已有模型，先完全卸载
                if self._model is not None:
                    logger.debug(f"   检测到已加载的模型，先卸载")
                    self._full_unload()
                    # 重新解绑（因为刚才卸载时可能清理了临时文件）
                    actual_path = _unbind_model_path(path)
                    self._unbound_model_path = actual_path if actual_path != path else None

                # 加载新模型
                self._model = YOLO(str(actual_path))
                self._current_model_hash = hash(str(path))

                logger.info(f"✅ 模型加载成功: {path.name}")

                # 显示GPU内存使用情况
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated() / 1024 / 1024
                    cached = torch.cuda.memory_reserved() / 1024 / 1024
                    logger.info(f"   GPU显存: 已分配 {allocated:.0f}MB, 已缓存 {cached:.0f}MB")

                return

            except Exception as e:
                logger.error(f"❌ 模型加载失败: {e}")
                # 加载失败时清理
                self._full_unload()
                raise

        if fb:
            self._model = YOLO(fb)
            self._current_model_hash = hash(fb)
            logger.info(f"⚠️ 使用预训练回退模型: {fb}")
            return

        raise FileNotFoundError(
            f"未找到自定义模型文件: {path}\n"
            "请将训练得到的 best.pt 复制到 weights/best.pt（或修改 config/app.yaml 中的 model_path）。\n"
            "若仅作联调，可将 inference.use_pretrained_fallback 设为 true。"
        )

    def predict(self, image_bgr: np.ndarray, conf_threshold: float = 0.25, iou_threshold: float = 0.5) -> List[Detection]:
        """运行YOLO预测并返回检测结果

        Args:
            image_bgr: 输入图像（BGR格式）
            conf_threshold: 置信度阈值，低于此值的检测结果将被过滤
            iou_threshold: NMS的IoU阈值，用于去除重叠的检测框
        """
        if self._model is None:
            raise RuntimeError("模型未加载，请先调用 load()")

        results = self._model.predict(
            source=image_bgr,
            verbose=False,
            conf=conf_threshold,
            iou=iou_threshold,
        )
        out: List[Detection] = []
        if not results:
            return out
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return out
        boxes = r0.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            xyxy = tuple(float(x) for x in boxes.xyxy[i].tolist())
            out.append(Detection(class_index=cls_id, confidence=conf, xyxy=xyxy))
        return out

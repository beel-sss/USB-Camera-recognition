# 🎯 ConveyorVision - USB Camera Industrial Recognition System

<p align="center">
  <strong>基于YOLOv8的工业视觉识别系统</strong><br>
  <em>支持实时检测、Modbus通信、批量标注、连拍预览</em>
</p>

---

## 📌 项目简介

ConveyorVision 是一套**完整的工业级USB摄像头视觉识别系统**，专为生产线物品检测与分类设计。

### 核心特性

| 功能模块 | 描述 |
|---------|------|
| 🎯 **YOLO目标检测** | 基于YOLOv8，支持多物品类型实时识别 |
| 📹 **摄像头采集** | USB摄像头实时预览、拍照、连拍模式 |
| 🏭 **Modbus工业通信** | 支持PLC/机器人触发、投票选举机制、断连提醒 |
| 🖱️ **导入标注模式** | 批量图片标注，鼠标滚轮切换，单张多目标 |
| 📷 **连拍结果预览** | 自动保存最近5帧图像及识别结果，可视化展示 |
| 🔧 **采集训练模式** | 实时框选标注，生成YOLO训练数据集 |
| ⚙️ **模型管理** | 多模型切换、自动路径解绑、置信度调节 |

---

## 🚀 快速开始

### 系统要求

- **操作系统**: Windows 10/11 (推荐)
- **Python版本**: Python 3.10+
- **硬件要求**: CPU i5+, RAM 8GB+ (推荐16GB), GPU可选
- **摄像头**: USB兼容摄像头 (推荐1080p)

### 安装步骤

`ash
# 1. 克隆仓库
git clone https://github.com/beel-sss/USB-Camera-recognition.git
cd ConveyorVision

# 2. 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate  # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 运行程序
python main.py
`

---

## 📸 使用指南

### 主要功能

#### 1️⃣ 实时识别模式
- 📹 实时视频流预览
- 🎯 边界框绘制（绿色矩形）
- 📊 置信度显示（百分比）

#### 2️⃣ 采集模式（训练数据）
- 按 Space 拍照并框选
- 按 / 切换物品类型
- 按 ESC 退出

#### 3️⃣ 导入图片批量标注 ⭐新增
- 先预览大图，再选择物品类型
- 🖱️ **鼠标滚轮切换图片**（向上=上一张，向下=下一张）
- 单张图片可标注多个不同类型的目标
- 支持600+张图片异步加载

#### 4️⃣ Modbus 工业通信
- 投票选举机制（5取多数）
- 连接断开弹窗提醒
- 地址端口记忆功能
- 连拍图像预览窗口

#### 5️⃣ 连拍结果预览
- 自动保存最近5帧图像
- PIL中文渲染（解决乱码）
- 点击放大查看细节

---

## 🏗️ 项目结构

`
ConveyorVision/
 main.py                 # 程序入口
 src/
    main_gui.py         # 主界面GUI（核心文件）
    yolo_module.py      # YOLO模型封装
    modbus_server.py    # Modbus通信服务
    ...
 models/                 # 模型权重文件 (.pt)
 captures/               # 临时拍照（不纳入Git）
 training_tasks/         # 训练数据（本地管理）
 docs/                   # 详细文档
 README.md              # 本文件
`

---

## 🐛 常见问题 (FAQ)

**Q: 为什么识别结果显示"???"？**
A: 已修复！使用PIL替代OpenCV绘制中文标签。

**Q: 按空格键退出采集模式而不是拍照？**
A: 已修复！使用 bind_all + takefocus=False 解决冲突。

**Q: 如何切换导入标注模式的图片？**
A: 使用 **鼠标滚轮**（向上=上一张，向下=下一张）！

---

## 📈 版本历史

### v1.0.0 (2026-05-15) - 正式发布版 ✨

#### 新增功能
- ✨ **导入标注模式重构**（鼠标滚轮切换、单张多目标）
- ✨ **连拍结果预览窗口**（PIL中文渲染、统计汇总）
- 🔧 **核心修复**（空格键冲突、datetime错误、变量未定义）
- 🏭 **Modbus增强**（断连提醒、地址记忆、投票机制）

#### 技术改进
- ind_all 替代 ind（全局快捷键优先）
- 按钮 	akefocus=False（防止拦截键盘事件）
- PIL中文渲染（微软雅黑/黑体字体）
- 三重防护机制（模式检测+事件隔离+异常容错）

---

## 📜 开源协议

本项目采用 **Unlicense** 协议（公共领域）

详见 [LICENSE](LICENSE) 文件

---

## 👨‍💻 贡献者

- **beel-sss** - 主要开发者 & 维护者

---

## ⭐ Star History

如果这个项目对你有帮助，欢迎给一个 ⭐ Star 支持一下！

---

<p align="center">
  <strong>Made with ❤️ by ConveyorVision Team</strong><br>
  <em>Powered by YOLOv8 • OpenCV • Tkinter • Modbus</em>
</p>

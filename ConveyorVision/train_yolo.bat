@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if "%~1"=="" (
  echo 用法: train_yolo.bat ^<数据集根目录^>
  echo 示例: train_yolo.bat "D:\data\conveyor"
  echo 目录需包含 images\train、labels\train、images\val、labels\val
  pause
  exit /b 1
)

if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  set "PY=python"
)

echo 生成 dataset.generated.yaml ...
"%PY%" scripts\generate_dataset_yaml.py --dataset-root "%~1"
if errorlevel 1 goto :fail

echo 开始训练（参数见 config\train.yaml）...
"%PY%" scripts\train_yolo_template.py
if errorlevel 1 goto :fail

echo.
echo 训练结束后请将 runs\detect 下本次任务目录中的 weights\best.pt 复制到 weights\best.pt（目录名见 config\train.yaml 的 run_name）
pause
exit /b 0

:fail
echo 执行出错。
pause
exit /b 1

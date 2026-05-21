"""
使用 Ultralytics Python API 训练检测模型。
参数默认来自 config/train.yaml，也可通过命令行覆盖。
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _detect_device() -> str:
    """自动检测可用设备，返回设备字符串"""
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "config" / "dataset.generated.yaml"))
    parser.add_argument("--project", default="")
    parser.add_argument("--name", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=0)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        print(f"Missing dataset config: {data_yaml}", file=sys.stderr, flush=True)
        sys.exit(1)

    train_cfg_path = ROOT / "config" / "train.yaml"
    if not train_cfg_path.is_file():
        print("Missing config/train.yaml", file=sys.stderr, flush=True)
        sys.exit(1)
    cfg = yaml.safe_load(train_cfg_path.read_text(encoding="utf-8")) or {}

    _log("=" * 50)
    _log("[1/5] Loading YOLO...")
    from ultralytics import YOLO
    _log("[1/5] OK - YOLO loaded")

    weights = str(args.weights or cfg.get("weights", "yolov8n.pt"))
    epochs = int(args.epochs or cfg.get("epochs", 100))
    imgsz = int(args.imgsz or cfg.get("imgsz", 640))
    run_name = str(args.name or cfg.get("run_name", "conveyor"))
    project = str(args.project or (ROOT / "runs" / "detect"))
    batch = None if args.batch < 0 else args.batch
    if batch is None:
        batch = cfg.get("batch", 16)

    device_raw = str(args.device or cfg.get("device", "") or "").strip()
    if device_raw:
        device = device_raw
    else:
        device = _detect_device()

    is_cpu = device.lower() == "cpu"

    _log(f"[2/5] Config:")
    _log(f"      weights: {weights}")
    _log(f"      dataset: {data_yaml}")
    _log(f"      epochs: {epochs}")
    _log(f"      imgsz: {imgsz}")
    _log(f"      batch: {batch}")
    _log(f"      device: {device} {'(CPU)' if is_cpu else '(GPU)'}")
    _log("")

    if is_cpu:
        _log("[TIP] CPU mode optimizations applied:")
        _log("  - AMP disabled (CPU not supported)")
        if platform.system() == "Windows":
            _log("  - Single-thread dataloader (avoid deadlock)")
        if batch > 4:
            old_batch = batch
            batch = 4
            _log(f"  - batch: {old_batch} -> {batch} (CPU recommended <=4)")
        _log("")

    _log(f"[3/5] Loading model: {weights} ...")
    model = YOLO(weights)
    _log("[3/5] OK - Model loaded")
    _log(f"[4/5] Starting training ({epochs} epochs)...")
    _log("-" * 50)

    train_kw = dict(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        project=project,
        name=run_name,
        verbose=True,
    )

    train_kw["batch"] = int(batch)
    train_kw["device"] = device

    if is_cpu:
        train_kw["amp"] = False
        if platform.system() == "Windows":
            train_kw["workers"] = 0
        else:
            train_kw["workers"] = 2
        train_kw["plots"] = False

    model.train(**train_kw)

    best = Path(project) / run_name / "weights" / "best.pt"
    _log("-" * 50)
    _log(f"[5/5] Training complete!")
    _log(f"BEST_MODEL_PATH={best.resolve().as_posix()}")


if __name__ == "__main__":
    main()

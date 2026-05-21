"""快速检查YOLO模型的类别定义"""

import sys
from pathlib import Path
import torch

def check_model_classes(model_path):
    print(f"\n{'='*60}")
    print(f"检查模型: {model_path.name}")
    print(f"{'='*60}")

    ckpt = torch.load(str(model_path), map_location='cpu', weights_only=False)

    if 'model' in ckpt:
        model = ckpt['model']

        if hasattr(model, 'names') and model.names:
            names = list(model.names)
            print(f"\n📌 类别数量: {len(names)}")
            print(f"\n📋 完整类别列表:")

            for idx, name in enumerate(names):
                print(f"   [{idx:2d}] {name}")

        if hasattr(model, 'train_args') and model.train_args:
            train_args = dict(model.train_args)
            print(f"\n⚙️ 训练参数:")
            for key in ['data', 'epochs', 'batch', 'imgsz']:
                if key in train_args:
                    print(f"   {key}: {train_args[key]}")

if __name__ == '__main__':
    models_dir = Path(__file__).parent.parent / "models"

    for pt_file in sorted(models_dir.glob("*.pt")):
        try:
            check_model_classes(pt_file)
        except Exception as e:
            print(f"\n❌ 错误: {e}")

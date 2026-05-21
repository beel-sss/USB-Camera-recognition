"""
根据 config/items.yaml 生成 Ultralytics 数据集 data.yaml 中的 names 顺序。
要求：class_index 为从 0 连续的整数，与标注类别 id 一致；增删物品后请重新划分数据集并训练。
用法（在项目根目录 ConveyorVision 下）:
  python scripts/generate_dataset_yaml.py --dataset-root D:/data/conveyor
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import ItemsCatalog  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, default=ROOT / "config" / "items.yaml")
    parser.add_argument("--dataset-root", type=Path, required=True, help="含 images/train, labels/train 的根目录")
    parser.add_argument("--out", type=Path, default=ROOT / "config" / "dataset.generated.yaml")
    args = parser.parse_args()

    catalog = ItemsCatalog.from_yaml_path(args.items)
    ordered = catalog.all_items()
    indices = [it.class_index for it in ordered]
    expected = list(range(len(ordered)))
    if sorted(indices) != expected:
        raise SystemExit(
            f"class_index 须为 0..{len(ordered)-1} 的排列；当前为 {sorted(indices)}。"
            "请编辑 items.yaml 使训练类别与模型输出一致。"
        )

    names = [it.name for it in ordered]
    root = args.dataset_root.resolve().as_posix()
    text = f"""# 由 scripts/generate_dataset_yaml.py 生成，请勿手改 id 顺序
path: {root}
train: images/train
val: images/val
nc: {len(names)}
names: {names}
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print("已写入:", args.out)


if __name__ == "__main__":
    main()

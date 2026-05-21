"""训练相关：生成 dataset.generated.yaml（供界面一键调用）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from .config_loader import ItemsCatalog


def generate_dataset_yaml(
    project_root: Path,
    dataset_root: Path,
    items_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
) -> Path:
    """
    根据 items.yaml 与数据集根目录生成 config/dataset.generated.yaml。
    dataset_root 下需包含 images/train、labels/train、images/val、labels/val。
    """
    items_path = items_path or (project_root / "config" / "items.yaml")
    out_path = out_path or (project_root / "config" / "dataset.generated.yaml")

    catalog = ItemsCatalog.from_yaml_path(items_path)
    ordered = catalog.all_items()
    indices = [it.class_index for it in ordered]
    expected = list(range(len(ordered)))
    if sorted(indices) != expected:
        raise ValueError(
            f"class_index 须为 0..{len(ordered) - 1} 的连续整数；当前为 {sorted(indices)}。"
            "请先修正 config/items.yaml。"
        )

    names = [it.name for it in ordered]
    root = dataset_root.resolve().as_posix()
    text = f"""# 由程序「一键生成数据配置」写入
path: {root}
train: images/train
val: images/val
nc: {len(names)}
names: {names}
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

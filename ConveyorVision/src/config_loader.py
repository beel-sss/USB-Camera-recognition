"""加载物品清单与应用配置；物品可增删，编号 id 与 YOLO class_index 独立维护。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


@dataclass(frozen=True)
class ItemRecord:
    id: int
    name: str
    order_type: str
    class_index: int


class ItemsCatalog:
    """由 items.yaml 构建：按 class_index 查业务编号与名称。"""

    def __init__(self, items: List[ItemRecord]):
        self._items = list(items)
        self._by_class: Dict[int, ItemRecord] = {}
        for it in self._items:
            if it.class_index in self._by_class:
                raise ValueError(
                    f"重复的 class_index={it.class_index}："
                    f"{self._by_class[it.class_index].name} 与 {it.name}"
                )
            self._by_class[it.class_index] = it
        ids = [it.id for it in self._items]
        if len(ids) != len(set(ids)):
            raise ValueError("物品 id 存在重复，请检查 items.yaml")

    @classmethod
    def from_yaml_path(cls, path: Path) -> "ItemsCatalog":
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "items" not in data:
            raise ValueError("items.yaml 根节点需包含 items 列表")
        raw: List[Any] = data["items"]
        items: List[ItemRecord] = []
        for row in raw:
            if not isinstance(row, dict):
                raise ValueError(f"无效的条目: {row}")
            items.append(
                ItemRecord(
                    id=int(row["id"]),
                    name=str(row["name"]),
                    order_type=str(row.get("order_type", "")),
                    class_index=int(row["class_index"]),
                )
            )
        return cls(items)

    def resolve(self, class_index: int) -> Optional[ItemRecord]:
        return self._by_class.get(int(class_index))

    def class_count(self) -> int:
        if not self._by_class:
            return 0
        return max(self._by_class.keys()) + 1

    def all_items(self) -> Tuple[ItemRecord, ...]:
        return tuple(sorted(self._items, key=lambda x: x.class_index))


def load_app_config(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    for key, val in overlay.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def load_merged_app_config(project_root: Path) -> Dict[str, Any]:
    """合并 config/app.yaml 与 config/user_settings.yaml（后者优先，用于界面保存的偏好）。"""
    base_path = project_root / "config" / "app.yaml"
    cfg = dict(load_app_config(base_path))
    user_path = project_root / "config" / "user_settings.yaml"
    if user_path.is_file():
        extra = yaml.safe_load(user_path.read_text(encoding="utf-8"))
        if isinstance(extra, dict):
            deep_merge(cfg, extra)
    return cfg

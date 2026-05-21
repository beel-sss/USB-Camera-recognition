"""识别结果格式化与业务规则（单物品、空传送带）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .config_loader import ItemRecord, ItemsCatalog
from .yolo_module import Detection


EMPTY_CONVEYOR_MSG = "传送带无物品"


@dataclass
class RecognitionOutcome:
    """success: 返回「编号：名称」；empty: 空传送带；none: 有框但无法映射配置。"""

    kind: str  # "success" | "empty" | "unmapped" | "low_conf"
    display_text: str
    item: Optional[ItemRecord] = None
    detection: Optional[Detection] = None


def pick_best_detection(
    detections: List[Detection],
    conf_threshold: float,
    catalog: ItemsCatalog,
) -> RecognitionOutcome:
    if not detections:
        return RecognitionOutcome(kind="empty", display_text=EMPTY_CONVEYOR_MSG)

    best = max(detections, key=lambda d: d.confidence)
    if best.confidence < conf_threshold:
        return RecognitionOutcome(
            kind="low_conf",
            display_text=EMPTY_CONVEYOR_MSG,
            detection=best,
        )

    item = catalog.resolve(best.class_index)
    if item is None:
        return RecognitionOutcome(
            kind="unmapped",
            display_text=f"未配置类别 class_index={best.class_index}，请更新 items.yaml 并训练模型",
            detection=best,
        )

    text = f"{item.id}：{item.name}"
    return RecognitionOutcome(
        kind="success",
        display_text=text,
        item=item,
        detection=best,
    )

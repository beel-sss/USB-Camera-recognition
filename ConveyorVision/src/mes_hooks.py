"""MES 对接预留：启动 / 停止 / 复位 与装配状态占位。"""

from __future__ import annotations

from enum import IntEnum
from typing import Callable, Dict, Optional


class MesSignal(IntEnum):
    START = 1
    STOP = 2
    RESET = 3


class AssemblyState(IntEnum):
    WAIT_SIGNAL = 1
    GRAB_LID = 2
    GRAB_BOX = 4
    WEIGHING = 8
    PRESS_LID = 16
    LASER = 32
    WAREHOUSE = 64
    DONE = 128


class MesStub:
    """后续可替换为 TCP/串口/OPC 等实现。"""

    def __init__(self) -> None:
        self._handlers: Dict[int, Callable[[], None]] = {}
        self.last_signal: Optional[int] = None

    def register(self, signal: MesSignal, fn: Callable[[], None]) -> None:
        self._handlers[int(signal)] = fn

    def emit(self, signal: int) -> None:
        self.last_signal = signal
        fn = self._handlers.get(signal)
        if fn:
            fn()

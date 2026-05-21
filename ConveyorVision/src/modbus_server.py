"""Modbus TCP Client (Master) for FANUC Robot communication.

本程序作为 Modbus TCP 主站（Client），主动连接工业机器人从站（Server/Slave）。
所有读写操作通过同一个TCP连接进行，使用线程锁保证安全。

Address mapping:
    Reg 40700      -> 触发拍照（从站写入，主站轮询读取）
    Reg 40720      -> 物品编号（主站写入，从站读取）
    Reg 40721      -> 状态码（主站写入，从站读取）
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class ModbusStatus(IntEnum):
    SUCCESS = 0
    NO_ITEM = 1
    ERROR = 2


@dataclass
class RecognitionResult:
    item_id: int = 0
    status: int = int(ModbusStatus.NO_ITEM)
    timestamp: float = 0.0
    confidence: float = 0.0
    item_name: str = ""


@dataclass
class DisconnectionInfo:
    """断连信息"""
    time: datetime
    error_msg: str
    error_type: str


class ModbusTCPServer:
    """Modbus TCP Client (Master) — 共享单连接 + 线程安全读写。

    轮询线程和结果写入共用同一连接，通过 _sock_lock 保证互斥。
    通过 log_callback 将关键日志回传给GUI显示。
    通过 disconnect_callback 在检测到连接断开时通知GUI弹窗。
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 502,
        reg_trigger: int = 40701,
        reg_item_id: int = 40721,
        reg_status: int = 40722,
        unit_id: int = 1,
    ) -> None:
        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.reg_trigger_addr = reg_trigger - 40000
        self.reg_item_id_addr = reg_item_id - 40000
        self.reg_status_addr = reg_status - 40000

        self._result = RecognitionResult()
        self._trigger_callback: Optional[Callable[[], None]] = None
        self._log_callback: Optional[Callable[[str], None]] = None
        self._disconnect_callback: Optional[Callable[[DisconnectionInfo], None]] = None
        self._running = False
        self._client: Any = None
        self._last_error: str = ""
        self._sock_lock = threading.Lock()

        # 断连检测相关
        self._disconnected: bool = False
        self._disconnect_info: Optional[DisconnectionInfo] = None
        self._disconnect_lock = threading.Lock()
        self._disconnect_notified: bool = False  # 是否已通知过GUI

    def set_log_callback(self, cb: Callable[[str], None]) -> None:
        self._log_callback = cb

    def set_disconnect_callback(self, cb: Callable[[DisconnectionInfo], None]) -> None:
        """设置断连回调函数，用于通知GUI显示弹窗"""
        self._disconnect_callback = cb

    def _log(self, msg: str) -> None:
        logger.info(msg)
        if self._log_callback:
            try:
                self._log_callback(f"[Modbus] {msg}")
            except Exception:
                pass

    def _check_and_notify_disconnect(self, error: Exception) -> None:
        """检测并通知连接断开（只通知一次）"""
        error_str = str(error)
        error_type = type(error).__name__

        # 检测是否是连接断开类型的错误
        is_disconnection = any(keyword in error_str.lower() for keyword in [
            '10054',  # 远程主机强迫关闭连接
            '10053',  # 软件导致连接中止
            '10058',  # 连接已被重置
            'connection reset',  # 连接被重置
            'connection refused',  # 连接被拒绝
            'broken pipe',  # 管道破裂
            'timeout',  # 超时
        ])

        if not is_disconnection:
            return

        with self._disconnect_lock:
            # 如果已经通知过，不再重复通知
            if self._disconnect_notified:
                return

            # 标记为已断连和已通知
            self._disconnected = True
            self._disconnect_notified = True

            # 记录断连信息
            now = datetime.now()
            self._disconnect_info = DisconnectionInfo(
                time=now,
                error_msg=error_str,
                error_type=error_type
            )

            # 输出单次日志（带时间戳）
            time_str = now.strftime("%H:%M:%S")
            self._log(f"⚠️ [{time_str}] 连接断开: [{error_type}] {error_str}")

            # 调用断连回调（在主线程中执行）
            if self._disconnect_callback and self._disconnect_info:
                try:
                    self._disconnect_callback(self._disconnect_info)
                except Exception as cb_err:
                    logger.error(f"断连回调异常: {cb_err}")

    def reset_disconnect_state(self) -> None:
        """重置断连状态（重新连接成功后调用）"""
        with self._disconnect_lock:
            self._disconnected = False
            self._disconnect_info = None
            self._disconnect_notified = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_disconnected(self) -> bool:
        return self._disconnected

    def set_result(self, item_id: int, status: int, item_name: str = "", confidence: float = 0.0) -> None:
        self._log(f"set_result开始: id={item_id} st={status} name={item_name} conf={confidence:.2f}")
        with threading.Lock():
            self._result = RecognitionResult(
                item_id=item_id, status=status, timestamp=time.time(),
                confidence=confidence, item_name=item_name,
            )
        addr = self.reg_item_id_addr
        acquired = self._sock_lock.acquire(timeout=3.0)
        if not acquired:
            self._log("set_result失败: 获取锁超时(3s)，可能存在死锁")
            return
        try:
            if not self._client or not self._running:
                self._log(f"set_result跳过: client={self._client is not None} running={self._running}")
                return
            wr = self._client.write_registers(addr, [item_id, status], device_id=self.unit_id)
            if wr.isError():
                self._log(f"set_result写入失败: {wr}")
                return
            rr = self._client.read_holding_registers(addr, count=2, device_id=self.unit_id)
            if rr.isError():
                self._log(f"set_result验证读失败: {rr}")
                return
            verify = list(rr.registers)
            self._log(f"set_result成功: 写入[{item_id},{status}] 验证返回{verify}")
        except Exception as e:
            self._log(f"set_result异常: {e}")
            self._check_and_notify_disconnect(e)
        finally:
            self._sock_lock.release()

    def get_result(self) -> RecognitionResult:
        return self._result

    def on_trigger(self, callback: Callable[[], None]) -> None:
        self._trigger_callback = callback

    def start(self) -> bool:
        if self._running:
            return True
        try:
            from pymodbus.client import ModbusTcpClient
            self._client = ModbusTcpClient(host=self.host, port=self.port)
            if not self._client.connect():
                self._last_error = f"无法连接到从站 {self.host}:{self.port}"
                return False
            self._running = True
            # 重置断连状态
            self.reset_disconnect_state()
            t = threading.Thread(target=self._poll_loop, daemon=True, name="ModbusClientPoll")
            t.start()
            self._log(f"主站已连接从站 {self.host}:{self.port}")
            return True
        except ImportError:
            self._last_error = "pymodbus 未安装"
            return False
        except Exception as e:
            self._last_error = str(e)
            return False

    def stop(self) -> None:
        self._running = False
        acquired = self._sock_lock.acquire(timeout=2.0)
        if acquired:
            if self._client:
                try:
                    self._client.close()
                except Exception:
                    pass
            self._sock_lock.release()
        self._log("主站已断开")

    def _safe_read(self, address: int, count: int = 1) -> Optional[List[int]]:
        acquired = self._sock_lock.acquire(timeout=2.0)
        if not acquired:
            return None
        try:
            rr = self._client.read_holding_registers(address, count=count, device_id=self.unit_id)
            if rr.isError():
                return None
            return list(rr.registers)
        except Exception as e:
            self._log(f"读取寄存器{address+1}异常: {e}")
            self._check_and_notify_disconnect(e)
            return None
        finally:
            self._sock_lock.release()

    def _safe_write(self, address: int, values: List[int]) -> bool:
        acquired = self._sock_lock.acquire(timeout=2.0)
        if not acquired:
            return False
        try:
            wr = self._client.write_registers(address, values, device_id=self.unit_id)
            return not wr.isError()
        except Exception as e:
            self._log(f"写入寄存器{address+1}异常: {e}")
            self._check_and_notify_disconnect(e)
            return False
        finally:
            self._sock_lock.release()

    def _poll_loop(self) -> None:
        last_val = 0
        consecutive_errors = 0
        max_consecutive_errors = 5  # 连续错误次数阈值

        while self._running:
            vals = self._safe_read(self.reg_trigger_addr, 1)

            if vals is None:
                consecutive_errors += 1
                # 如果连续多次读取失败，可能连接已断开
                if consecutive_errors >= max_consecutive_errors and not self._disconnect_notified:
                    self._check_and_notify_disconnect(
                        Exception(f"连续{max_consecutive_errors}次读取失败，疑似连接断开")
                    )
            else:
                # 读取成功，重置错误计数器
                consecutive_errors = 0
                # 如果之前标记为断连但现在恢复了，可以在这里处理重连逻辑
                val = vals[0]
                if val != last_val and val != 0 and self._trigger_callback is not None:
                    self._log(f"检测到触发信号: 寄存器{self.reg_trigger_addr+1}={val}")
                    try:
                        self._trigger_callback()
                    except Exception as cb_err:
                        self._log(f"触发回调异常: {cb_err}")
                    self._safe_write(self.reg_trigger_addr, [0])
                    val = 0
                last_val = val

            time.sleep(0.15)


def create_modbus_server(config: Optional[Dict] = None) -> Optional[ModbusTCPServer]:
    cfg = config or {}
    return ModbusTCPServer(
        host=cfg.get("host", "127.0.0.1"),
        port=cfg.get("port", 502),
        reg_trigger=cfg.get("reg_trigger", 40700),
        reg_item_id=cfg.get("reg_item_id", 40720),
        reg_status=cfg.get("reg_status", 40721),
    )

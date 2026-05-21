"""Web API server for MES system integration.

Provides:
  - REST API for MES to query/control the vision system
  - WebSocket for real-time status push
  - Embedded HTML page (can be iframed in MES)
  - CORS support for cross-origin access

API Endpoints:
  GET  /api/status          -> current system status
  GET  /api/result          -> latest recognition result
  POST /api/trigger          -> trigger a capture & recognition
  GET  /api/items            -> list of configured items
  GET  /api/history          -> recognition history
  POST /api/train/start     -> start training
  GET  /api/train/status     -> training progress
  WS   /ws                  -> real-time event stream
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SystemStatus:
    """Current system status exposed via API."""
    camera_open: bool = False
    model_loaded: bool = False
    model_name: str = ""
    collecting: bool = False
    training: bool = False
    modbus_running: bool = False
    web_server_running: bool = False
    fps: float = 0.0
    total_recognitions: int = 0
    success_count: int = 0
    empty_count: int = 0
    uptime_seconds: float = 0.0


@dataclass
class APIRecognitionResult:
    """Recognition result in API format."""
    item_id: int = 0
    item_name: str = ""
    confidence: float = 0.0
    status: str = "idle"
    timestamp: str = ""
    image_path: str = ""


class WebAPIServer:
    """Lightweight Flask-based Web API for MES integration.

    Usage:
        api = WebAPIServer(host="0.0.0.0", port=8080)
        api.on_trigger_capture(my_callback)
        api.start()
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        debug: bool = False,
        cors_origins: Optional[List[str]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.debug = debug
        self.cors_origins = cors_origins or ["*"]

        self._status = SystemStatus()
        self._start_time: float = time.time()
        self._latest_result: APIRecognitionResult = APIRecognitionResult()
        self._history: List[Dict] = []
        self._max_history: int = 200

        self._trigger_callback: Optional[Callable[[], Dict]] = None
        self._get_items_callback: Optional[Callable[[], List[Dict]]] = None
        self._get_stats_callback: Optional[Callable[[], Dict]] = None

        self._running = False
        self._server_thread: Optional[threading.Thread] = None
        self._app: Any = None
        self._socketio: Any = None
        self._last_error: str = ""

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def update_status(self, **kwargs) -> None:
        """Update system status fields."""
        for k, v in kwargs.items():
            if hasattr(self._status, k):
                setattr(self._status, k, v)
        self._status.uptime_seconds = time.time() - self._start_time

    def set_result(
        self,
        item_id: int = 0,
        item_name: str = "",
        confidence: float = 0.0,
        status: str = "idle",
        timestamp: str = "",
        image_path: str = "",
    ) -> None:
        """Set latest recognition result and add to history."""
        from datetime import datetime as _dt

        result = APIRecognitionResult(
            item_id=item_id,
            item_name=item_name,
            confidence=confidence,
            status=status,
            timestamp=timestamp or _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
            image_path=image_path,
        )
        self._latest_result = result

        record = {
            "time": result.timestamp,
            "id": item_id,
            "name": item_name,
            "confidence": round(confidence, 4),
            "status": status,
        }
        self._history.append(record)
        if len(self._history) > self._max_history:
            self._history.pop(0)

        self._emit_ws("recognition_result", record)

    def on_trigger_capture(self, callback: Callable[[], Dict]) -> None:
        """Register callback when API triggers capture."""
        self._trigger_callback = callback

    def on_get_items(self, callback: Callable[[], List[Dict]]) -> None:
        """Register callback to get items list."""
        self._get_items_callback = callback

    def on_get_stats(self, callback: Callable[[], Dict]) -> None:
        """Register callback to get stats."""
        self._get_stats_callback = callback

    def start(self) -> bool:
        """Start the Web API server in background thread."""
        if self._running:
            logger.warning("Web API already running")
            return True

        try:
            from flask import Flask, jsonify, request
            from flask_cors import CORS
            from flask_socketio import SocketIO, emit

            app = Flask(__name__, static_folder=None)
            CORS(app, origins=self.cors_origins)
            socketio = SocketIO(app, cors_allowed_origins=self.cors_origins, async_mode="threading")

            self._app = app
            self._socketio = socketio

            @app.route("/")
            def index():
                return self._get_embed_page()

            @app.route("/embed")
            def embed():
                return self._get_embed_page()

            @app.route("/api/status", methods=["GET"])
            def api_status():
                self.update_status(uptime_seconds=time.time() - self._start_time)
                cb = self._get_stats_callback
                if cb:
                    try:
                        stats = cb()
                        self.update_status(**stats)
                    except Exception:
                        pass
                return jsonify(asdict(self._status))

            @app.route("/api/result", methods=["GET"])
            def api_result():
                r = self._latest_result
                return jsonify({
                    "item_id": r.item_id,
                    "item_name": r.item_name,
                    "confidence": r.confidence,
                    "status": r.status,
                    "timestamp": r.timestamp,
                    "image_path": r.image_path,
                })

            @app.route("/api/trigger", methods=["POST"])
            def api_trigger():
                cb = self._trigger_callback
                if not cb:
                    return jsonify({"error": "No trigger handler registered"}), 501
                try:
                    result = cb()
                    return jsonify({"success": True, "result": result})
                except Exception as e:
                    logger.error("API trigger error: %s", e)
                    return jsonify({"success": False, "error": str(e)}), 500

            @app.route("/api/items", methods=["GET"])
            def api_items():
                cb = self._get_items_callback
                if cb:
                    try:
                        return jsonify(cb())
                    except Exception:
                        pass
                return jsonify([])

            @app.route("/api/history", methods=["GET"])
            def api_history():
                limit = request.args.get("limit", 50, type=int)
                return jsonify(self._history[-limit:])

            @socketio.on("connect")
            def ws_connect():
                emit("status", asdict(self._status))
                logger.info("WebSocket client connected")

            @socketio.on("disconnect")
            def ws_disconnect():
                logger.info("WebSocket client disconnected")

            @socketio.on("subscribe")
            def ws_subscribe(data):
                channels = data.get("channels", []) if data else []
                logger.info("WS subscribe: %s", channels)

            self._running = True
            self._server_thread = threading.Thread(
                target=self._run_server,
                args=(socketio,),
                daemon=True,
                name="WebAPIServer",
            )
            self._server_thread.start()

            self.update_status(web_server_running=True)
            logger.info("Web API server started at http://%s:%d", self.host, self.port)
            return True

        except ImportError as e:
            missing = str(e).split("'")[-2] if "'" in str(e) else str(e)
            logger.error("Missing dependency: %s. Run: pip install flask flask-socketio flask-cors", missing)
            self._last_error = f"缺少依赖: {missing}"
            return False
        except Exception as e:
            logger.error("Failed to start Web API: %s", e)
            self._running = False
            self._last_error = str(e)
            raise

    def stop(self) -> None:
        """Stop the Web API server."""
        self._running = False
        self.update_status(web_server_running=False)
        if self._socketio:
            try:
                self._socketio.stop()
            except Exception:
                pass
        if self._server_thread and self._server_thread.is_alive():
            self._server_thread.join(timeout=5)
        logger.info("Web API server stopped")

    def _emit_ws(self, event: str, data: Any) -> None:
        """Emit event to all connected WebSocket clients."""
        if self._socketio:
            try:
                self._socketio.emit(event, data)
            except Exception:
                pass

    def _run_server(self, socketio: Any) -> None:
        try:
            socketio.run(
                self._app,
                host=self.host,
                port=self.port,
                debug=False,
                use_reloader=False,
                log_output=False,
            )
        except Exception as e:
            if self._running:
                logger.error("Web API server error: %s", e)
        finally:
            self._running = False

    def _get_embed_page(self) -> str:
        """Return minimal HTML page that can be embedded in MES via iframe."""
        return '''<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>ConveyorVision</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
background:#f5f5f5;color:#333}
.header{background:#2563eb;color:#fff;padding:12px 20px;font-size:15px;font-weight:600;display:flex;align-items:center;gap:10px}
.status-bar{display:flex;gap:12px;padding:10px 16px;background:#fff;border-bottom:1px solid #e5e7eb;flex-wrap:wrap}
.badge{display:inline-block;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:600}
.badge-ok{background:#dcfce7;color:#166534}.badge-warn{background:#fef9c3;color:#854d0e}
.badge-err{background:#fee2e2;color:#991b1b}.badge-off{background:#f3f4f6;color:#6b7280}
.main{padding:16px;display:flex;gap:16px;flex-wrap:wrap}
.card{background:#fff;border-radius:8px;border:1px solid #e5e7eb;padding:16px;flex:1;min-width:200px}
.card h3{font-size:14px;color:#6b7280;margin-bottom:10px;text-transform:uppercase;letter-spacing:.5px}
.result-item{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #f3f4f6}
.result-label{color:#6b7280}
.result-value{font-weight:600}
.btn{display:inline-block;padding:8px 16px;border:none;border-radius:6px;cursor:pointer;font-weight:600;font-size:13px}
.btn-primary{background:#2563eb;color:#fff}
.btn-primary:hover{background:#1d4ed8}
.btn-primary:disabled{background:#93c5fd;cursor:not-allowed}
.history-list{max-height:200px;overflow-y:auto}
.h-row{display:flex;justify-content:space-between;padding:5px 0;font-size:13px;border-bottom:1px solid #f9fafb}
#log-area{font-family:monospace;font-size:12px;background:#1e293b;color:#e2e8f0;padding:12px;border-radius:6px;max-height:150px;overflow-y:auto;margin-top:10px}
</style></head><body>
<div class="header"><span>&#128249;</span> ConveyorVision <span style="font-size:11px;opacity:.7">MES Embed</span></div>
<div class="status-bar" id="statusBar"></div>
<div class="main">
<div class="card"><h3>Recognition Result</h3>
<div id="resultArea"><p style="color:#999">Waiting...</p></div></div>
<div class="card"><h3>Control</h3>
<button class="btn btn-primary" id="btnTrigger" onclick="doTrigger()">Trigger Capture</button>
<p style="font-size:11px;color:#999;margin-top:8px">Click to capture &amp; recognize</p></div>
<div class="card" style="flex:2;min-width:300px"><h3>Recent History</h3>
<div class="history-list" id="historyList"></div></div>
</div>
<div class="card" style="margin:16px"><h3>System Log</h3>
<div id="logArea">Connecting...</div></div>
<script>
let ws,connected=false;
function connect(){const proto=location.protocol==='https:'?'wss':'ws';
ws=new WebSocket(proto+'://'+location.host+'/ws');
ws.onopen=function(){connected=true;addLog('Connected')};
ws.onclose=function(){connected=false;addLog('Disconnected - reconnecting...');setTimeout(connect,3000)};
ws.onmessage=function(e){try{const d=JSON.parse(e.data);handleEvent(d)}catch{}}}
function handleEvent(d){if(d.type==='status')updateStatus(d.data);if(d.type==='recognition_result')addHistory(d.data)}
function updateStatus(s){const sb=document.getElementById('statusBar');sb.innerHTML='';
Object.entries(s).forEach(([k,v])=>{if(k.startsWith('_'))return;let c='badge-off';if(k.includes('camera')||k.includes('model'))c=v?'badge-ok':'badge-off';else if(k==='training')c=v?'badge-warn':'badge-off';sb.innerHTML+='<span class="badge '+c+'">'+k+': '+v+'</span>'})}
function addHistory(r){const l=document.getElementById('historyList'),row=document.createElement('div');row.className='h-row';row.innerHTML='<span>'+r.time+'</span><span>'+r.name+'</span><span>'+(r.confidence*100).toFixed(0)+'%</span>';l.insertBefore(row,l.firstChild);while(l.children>30)l.removeChild(l.lastChild)}
function doTrigger(){const b=document.getElementById('btnTrigger');b.disabled=true;b.textContent='Capturing...';fetch('/api/trigger',{method:'POST'}).then(r=>r.json()).then(d=>{addLog('Trigger: '+(d.success?'OK':d.error));b.disabled=false;b.textContent='Trigger Capture'}).catch(e=>{b.disabled=false;b.textContent='Trigger Capture'})}
function addLog(msg){const la=document.getElementById('logArea'),t=new Date().toLocaleTimeString();la.textContent='['+t+'] '+msg+'\\n'+la.textContent;la.scrollTop=0}
connect();setInterval(function(){fetch('/api/result').then(r=>r.json()).then(r=>{if(r.status!=='idle'){document.getElementById('resultArea').innerHTML='<div class="result-item"><span class="result-label">Item ID</span><span class="result-value">'+r.item_id+'</span></div><div class="result-item"><span class="result-label">Name</span><span class="result-value">'+r.item_name+'</span></div><div class="result-item"><span class="result-label">Confidence</span><span class="result-value">'+(r.confidence*100).toFixed(1)+'%</span></div><div class="result-item"><span class="result-label">Status</span><span class="result-value">'+r.status+'</span></div><div style="font-size:11px;color:#999;margin-top:8px">'+r.timestamp+'</div>'}})},2000);
</script></body></html>'''


def create_web_api(config: Optional[Dict] = None) -> Optional[WebAPIServer]:
    """Factory function to create Web API from config dict."""
    cfg = config or {}
    return WebAPIServer(
        host=cfg.get("host", "0.0.0.0"),
        port=cfg.get("port", 8080),
        debug=cfg.get("debug", False),
        cors_origins=cfg.get("cors_origins", ["*"]),
    )

import logging
import json
from datetime import datetime
from typing import Any


class IngestionLogger:
    """Structured logger that captures events for the PDF report."""

    def __init__(self):
        self.events = []
        self._setup_console_logger()

    def _setup_console_logger(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        self.logger = logging.getLogger("sd2sr")

    def log(self, level: str, message: str, data: dict[str, Any] | None = None):
        event = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": level,
            "message": message,
            "data": data or {},
        }
        self.events.append(event)
        log_fn = getattr(self.logger, level.lower(), self.logger.info)
        log_fn(f"{message} | {json.dumps(data or {})}")

    def info(self, message: str, data: dict | None = None):
        self.log("INFO", message, data)

    def warning(self, message: str, data: dict | None = None):
        self.log("WARNING", message, data)

    def error(self, message: str, data: dict | None = None):
        self.log("ERROR", message, data)

    def get_summary(self) -> list[dict]:
        return self.events

    def get_summary_text(self) -> str:
        lines = []
        for e in self.events:
            lines.append(f"[{e['level']}] {e['timestamp'][:19]} — {e['message']}")
        return "\n".join(lines)

"""Stand-alone systemd failure notice using only the system Python library."""

import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> int:
    """Read credential paths supplied by the unit even if the checkout is missing."""
    try:
        token, chat = (Path(arg).read_text().strip() for arg in sys.argv[1:])
        request = Request(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data=json.dumps(
                {
                    "chat_id": chat,
                    "text": "Claude Code 夜间检查未能正常结束或发送通知，请检查用户服务日志。",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            return 0 if json.load(response).get("ok") is True else 1
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

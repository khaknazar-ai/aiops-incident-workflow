from __future__ import annotations

import json
import sys
import time


def main() -> None:
    mode = sys.argv[1]
    for line in sys.stdin:
        request = json.loads(line)
        request_id = request.get("id")
        if "id" not in request:
            continue
        if mode == "malformed":
            print("not-json", flush=True)
            return
        if mode == "oversized":
            print(
                json.dumps({"jsonrpc": "2.0", "id": request_id, "result": {"padding": "x" * 5000}}),
                flush=True,
            )
            return
        if mode == "timeout":
            time.sleep(5)
            return
        if request.get("method") == "initialize":
            print(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {},
                            "serverInfo": {"name": "fixture", "version": "0"},
                        },
                    }
                ),
                flush=True,
            )
        elif request.get("method") == "tools/list":
            tools = [{"name": "get_service_status"}] if mode == "discovery" else []
            print(
                json.dumps({"jsonrpc": "2.0", "id": request_id, "result": {"tools": tools}}),
                flush=True,
            )
        else:
            print(
                json.dumps({"jsonrpc": "2.0", "id": request_id, "result": {}}),
                flush=True,
            )


if __name__ == "__main__":
    main()

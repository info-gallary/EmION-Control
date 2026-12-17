"""Entry point: `python -m control_center` starts the Swarm Control Center."""

from __future__ import annotations

import argparse
import os
import threading
import webbrowser


def main():
    ap = argparse.ArgumentParser(description="EmION-RPi Swarm Control Center")
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default all interfaces)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="don't open the GUI")
    ap.add_argument("--advertise-host", default=os.environ.get("EMION_GS_HOST"),
                    help="IP the Pis use to reach this GS (e.g. 192.168.137.1 on a "
                         "Windows hotspot); default: auto-detect")
    args = ap.parse_args()

    import uvicorn
    from . import server
    server.SERVER_PORT = args.port
    server.ADVERTISE_HOST = args.advertise_host

    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open,
                        args=(f"http://127.0.0.1:{args.port}",)).start()

    print(f"\n  EmION-RPi Swarm Control Center")
    print(f"  GUI:            http://127.0.0.1:{args.port}")
    print(f"  Swarm address:  {server.server_base()}  (agents report here)\n")
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

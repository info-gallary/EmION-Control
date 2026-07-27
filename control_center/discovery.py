"""Network discovery: find Raspberry Pis on the local subnet.

Threaded TCP scan for open SSH (22) and/or agent (8800) ports across a
/24 subnet. Works from any laptop with no extra dependencies or root.
"""

from __future__ import annotations

import concurrent.futures
import ipaddress
import socket


def _probe(host: str, ports: tuple[int, ...], timeout: float) -> dict | None:
    open_ports = []
    for port in ports:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                open_ports.append(port)
        except OSError:
            continue
    if not open_ports:
        return None
    try:
        name = socket.gethostbyaddr(host)[0]
    except OSError:
        name = ""
    return {"host": host, "hostname": name, "open_ports": open_ports,
            "likely_rpi": "raspberry" in name.lower() or "rpi" in name.lower()}


def local_subnet() -> str:
    """Best-effort local /24 from the default-route interface."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except OSError:
        ip = "192.168.1.1"
    finally:
        s.close()
    return str(ipaddress.ip_network(f"{ip}/24", strict=False))


def scan(subnet: str | None = None, ports: tuple[int, ...] = (22, 8800),
         timeout: float = 0.6) -> list[dict]:
    subnet = subnet or local_subnet()
    net = ipaddress.ip_network(subnet, strict=False)
    hosts = [str(h) for h in net.hosts()]
    found = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=128) as pool:
        for res in pool.map(lambda h: _probe(h, ports, timeout), hosts):
            if res:
                found.append(res)
    return found

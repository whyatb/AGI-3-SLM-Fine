"""Verification-only launcher that rejects external Python network connections.

It does not change Windows networking or firewall settings. Run on a spare port
or stop the ordinary server first. A real disconnected-computer check is still
documented in the README, including the browser itself.
"""

import ipaddress
import json
from pathlib import Path
import socket
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
evidence_path = PROJECT_ROOT / ".runtime" / "offline-network-attempts.jsonl"
evidence_path.parent.mkdir(exist_ok=True)
evidence_path.write_text("", encoding="utf-8")


def check_host(host):
    if host in (None, "", "localhost", b"localhost"):
        return
    if isinstance(host, bytes):
        host = host.decode("ascii")
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    with evidence_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"blocked_host": str(host)}) + "\n")
    raise OSError(f"Offline verification blocked external network access to {host}.")


original_connect = socket.socket.connect
original_connect_ex = socket.socket.connect_ex
original_getaddrinfo = socket.getaddrinfo


def local_connect(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        check_host(address[0])
    return original_connect(sock, address)


def local_connect_ex(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        check_host(address[0])
    return original_connect_ex(sock, address)


def local_getaddrinfo(host, *args, **kwargs):
    check_host(host)
    return original_getaddrinfo(host, *args, **kwargs)


if __name__ == "__main__":
    socket.socket.connect = local_connect
    socket.socket.connect_ex = local_connect_ex
    socket.getaddrinfo = local_getaddrinfo
    from app.settings import configure_offline_environment
    configure_offline_environment()
    import uvicorn
    print("Verification mode: external Python sockets/DNS blocked; Windows networking unchanged.", flush=True)
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, workers=1, access_log=False)

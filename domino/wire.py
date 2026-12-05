"""Tiny length-prefixed JSON + binary protocol between the app and the ROS 2 bridge.

Standard library only: the bridge runs under the system Python that owns rclpy, the app runs in its
own virtualenv, and the two must not need a common numpy/pickle version.

message := uint32 header_len | uint32 blobs_len | header(json, utf-8) | blobs
header["_blobs"] lists the byte length of every blob, in order.
"""
from __future__ import annotations

import json
import socket
import struct


def send_msg(sock: socket.socket, header: dict, blobs=()) -> None:
    h = dict(header)
    h["_blobs"] = [len(b) for b in blobs]
    hb = json.dumps(h).encode("utf-8")
    sock.sendall(struct.pack("<II", len(hb), sum(h["_blobs"])) + hb + b"".join(blobs))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return bytes(buf)


def recv_msg(sock: socket.socket) -> tuple[dict, list[bytes]]:
    hl, bl = struct.unpack("<II", _recv_exact(sock, 8))
    header = json.loads(_recv_exact(sock, hl).decode("utf-8"))
    raw = _recv_exact(sock, bl) if bl else b""
    blobs, off = [], 0
    for n in header.get("_blobs", []):
        blobs.append(raw[off:off + n])
        off += n
    return header, blobs


def request(host: str, port: int, op: str, timeout: float = 5.0, blobs=(), **params) -> tuple[dict, list[bytes]]:
    """One request / one reply on a fresh connection (cheap on localhost, trivially thread-safe)."""
    with socket.create_connection((host, port), timeout=min(timeout, 3.0)) as s:
        s.settimeout(timeout)
        send_msg(s, {"op": op, **params}, blobs)
        return recv_msg(s)

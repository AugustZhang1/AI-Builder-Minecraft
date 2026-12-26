"""Minimal Minecraft RCON client (standard library only)."""
from __future__ import annotations

import socket
import struct
import threading

COMMAND, LOGIN = 2, 3
MAX_COMMAND_BYTES = 1400  # the server drops the connection when a packet doesn't fit its 1460-byte buffer
REPLY_PART = 4096         # longer replies come as several packets of this many characters


class RconError(Exception):
    pass


class _Dropped(RconError):
    """The server closed the connection."""


class Rcon:
    """One RCON connection, opened at the first command. Threads may share it; commands run one at a time."""

    def __init__(self, host: str, port: int, password: str, timeout: float = 30.0):
        self.host, self.port, self.password, self.timeout = host, port, password, timeout
        self.sock: socket.socket | None = None
        self.lock = threading.Lock()
        self.next_id = 1

    def _send(self, kind: int, body: bytes) -> int:
        req_id = self.next_id
        self.next_id = req_id % 0x7FFFFFFF + 1
        data = struct.pack("<ii", req_id, kind) + body + b"\x00\x00"
        self.sock.sendall(struct.pack("<i", len(data)) + data)
        return req_id

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise _Dropped("connection closed")
            buf += chunk
        return bytes(buf)

    def _recv(self) -> tuple[int, str]:
        (length,) = struct.unpack("<i", self._recv_exact(4))
        data = self._recv_exact(length)
        return struct.unpack("<i", data[:4])[0], data[8:-2].decode("utf-8", errors="replace")

    def _reply(self, req_id: int) -> str:
        """The reply to req_id, put together from its packets."""
        parts: list[str] = []
        end_id = None
        while True:
            got_id, body = self._recv()
            if got_id == req_id:
                parts.append(body)
                if len(body) < REPLY_PART:
                    break
                if end_id is None:  # maybe more: the answer to an empty command marks the end
                    end_id = self._send(COMMAND, b"")
            elif got_id == end_id:
                return "".join(parts)
        if end_id is not None:
            while self._recv()[0] != end_id:
                pass
        return "".join(parts)

    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        req_id = self._send(LOGIN, self.password.encode("utf-8"))
        if self._recv()[0] != req_id:
            self.close()
            raise RconError("RCON login failed (wrong password?)")

    def close(self) -> None:
        if self.sock:
            self.sock.close()
            self.sock = None

    def command(self, cmd: str) -> str:
        """Run one command and return the reply. If the link dropped (the server restarted), reconnects
        once and sends it again; after a timeout it does not, since the server may still run it."""
        body = cmd.encode("utf-8")
        if len(body) > MAX_COMMAND_BYTES:
            raise RconError(f"command too long for RCON ({len(body)} bytes)")
        with self.lock:
            for retry in (True, False):
                try:
                    if self.sock is None:
                        self.connect()
                    return self._reply(self._send(COMMAND, body))
                except TimeoutError as e:
                    self.close()
                    raise RconError(f"no reply from the server in {self.timeout:.0f} s") from e
                except (OSError, _Dropped):
                    self.close()
                    if not retry:
                        raise
        raise AssertionError("unreachable")

import socket
import struct
import threading

import pytest

from mcmcp.rcon import Rcon, RconError


class Server:
    """A pretend RCON server that behaves like Minecraft's: one packet per read, long replies in parts."""

    def __init__(self, replies: dict[str, str]):
        self.replies, self.got, self.drop, self.silent = replies, [], 0, False
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                sock, _ = self.listener.accept()
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                return
            threading.Thread(target=self._serve, args=(sock,), daemon=True).start()

    def _serve(self, sock):
        def send(req, kind, body):
            data = struct.pack("<ii", req, kind) + body + b"\0\0"
            sock.sendall(struct.pack("<i", len(data)) + data)

        with sock:
            while data := sock.recv(1460):
                length, req, kind = struct.unpack("<iii", data[:12])
                if length != len(data) - 4:
                    return
                body = data[12:-2].decode()
                if kind == 3:
                    send(req if body == "secret" else -1, 2, b"")
                    continue
                if body:
                    self.got.append(body)
                if self.drop:
                    self.drop -= 1
                    return
                if self.silent:
                    continue
                text = self.replies.get(body, "ok").encode()
                for i in range(0, max(len(text), 1), 4096):
                    send(req, 0, text[i : i + 4096])


@pytest.fixture
def server():
    s = Server({"long": "x" * 10000, "exact": "y" * 4096, "umlaut": "é" * 10})
    yield s
    s.listener.close()


def client(server, **kwargs):
    return Rcon("127.0.0.1", server.port, kwargs.pop("password", "secret"), **kwargs)


def test_replies(server):
    r = client(server)
    assert r.command("hi") == "ok"
    assert r.command("long") == "x" * 10000
    assert r.command("exact") == "y" * 4096
    assert r.command("umlaut") == "é" * 10
    assert r.command("hi") == "ok", "nothing of the long replies is left over"


def test_wrong_password(server):
    with pytest.raises(RconError, match="login"):
        client(server, password="nope").command("hi")


def test_too_long_commands_are_refused_before_they_break_the_link(server):
    r = client(server)
    with pytest.raises(RconError, match="too long"):
        r.command("x" * 1500)
    assert r.command("hi") == "ok"


def test_a_dropped_link_reconnects_once(server):
    r = client(server)
    r.command("hi")
    server.drop = 1
    assert r.command("again") == "ok" and server.got == ["hi", "again", "again"]
    server.drop = 2
    with pytest.raises((RconError, OSError)):
        r.command("gone")
    assert r.command("hi") == "ok"


def test_a_timeout_does_not_run_the_command_twice(server):
    r = client(server, timeout=0.2)
    server.silent = True
    with pytest.raises(RconError, match="no reply"):
        r.command("slow")
    assert server.got == ["slow"]


def test_threads_can_share_it(server):
    r, wrong = client(server), []

    def work():
        for _ in range(30):
            if r.command("long") != "x" * 10000 or r.command("hi") != "ok":
                wrong.append(1)

    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert not wrong

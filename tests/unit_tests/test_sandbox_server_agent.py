"""The sandbox server's agent user: detection, account set-up, the file opener and the routes.

Switching to another user needs root, so these tests use a stand-in agent with this process's own
uid that sets only the environment; the real switch is covered by the live tests
(tests/integration_tests/test_sandbox_agent_user.py).
"""

from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from pathlib import Path

import httpx
import pytest

from langchain_digitalocean_microvm import sandbox_server as srv

TOKEN = "t0ken"


class SelfAgent(srv.Agent):
    """An agent user that is this process's own user: no setuid, the agent environment only."""

    def __init__(self, home: str = "/home/sandbox") -> None:
        super().__init__(os.getuid(), os.getgid(), "sandbox", home)

    def popen_kwargs(self) -> dict:
        return {"env": self.env(dict(os.environ))}


# ---------------------------------------------------------------- detection and environment


def test_agent_from_env_needs_the_variable_and_root():
    assert srv.agent_from_env({}, 0) is None
    assert srv.agent_from_env({"SANDBOX_AGENT_UID": "1000"}, 501) is None  # not root: run as ourselves
    agent = srv.agent_from_env({"SANDBOX_AGENT_UID": "1000"}, 0)
    assert agent is not None and (agent.uid, agent.gid) == (1000, 1000)
    agent = srv.agent_from_env({"SANDBOX_AGENT_UID": "1000", "SANDBOX_AGENT_GID": "2000"}, 0)
    assert agent is not None and agent.gid == 2000


@pytest.mark.parametrize("env", [{"SANDBOX_AGENT_UID": "0"}, {"SANDBOX_AGENT_UID": "1000", "SANDBOX_AGENT_GID": "0"}])
def test_agent_from_env_refuses_root(env):
    with pytest.raises(ValueError, match="other than root"):
        srv.agent_from_env(env, 0)


def test_agent_env_drops_server_variables():
    env = srv.Agent(1000, 1000).env({"PATH": "/bin", "SANDBOX_TOKEN": "x", "SANDBOX_AGENT_UID": "1000",
                                     "PORT": "8080", "HOME": "/root", "LANG": "C.UTF-8"})
    assert env == {"PATH": "/bin", "LANG": "C.UTF-8", "HOME": "/home/sandbox", "USER": "sandbox", "LOGNAME": "sandbox"}


def test_popen_kwargs_switch_user_and_clear_groups():
    kwargs = srv.Agent(1000, 1001).popen_kwargs()
    assert (kwargs["user"], kwargs["group"], kwargs["extra_groups"]) == (1000, 1001, [])
    assert not any(k.startswith("SANDBOX_") for k in kwargs["env"])


# ---------------------------------------------------------------- account set-up


def _root(tmp_path: Path) -> Path:
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc" / "passwd").write_text("root:x:0:0:root:/root:/bin/bash\n")
    (tmp_path / "etc" / "group").write_text("root:x:0:\n")
    (tmp_path / "tmp").mkdir()
    return tmp_path


def test_prepare_adds_the_account_once(tmp_path):
    root = _root(tmp_path)
    me = srv.Agent(os.getuid(), os.getgid())
    for _ in range(2):  # idempotent
        agent = srv.prepare_agent(me, str(root))
    passwd = (root / "etc" / "passwd").read_text().splitlines()
    assert passwd[1:] == [f"sandbox:x:{me.uid}:{me.gid}::/home/sandbox:/bin/sh"]
    assert (root / "etc" / "group").read_text().splitlines()[1:] == [f"sandbox:x:{me.gid}:"]
    assert (agent.name, agent.home) == ("sandbox", "/home/sandbox")
    assert (root / "home" / "sandbox").is_dir()
    assert stat.S_IMODE((root).stat().st_mode) == 0o1777
    assert stat.S_IMODE((root / "tmp").stat().st_mode) == 0o1777
    assert stat.S_IMODE((root / "var" / "lib" / "microvm-sandbox").stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "var" / "lib" / "microvm-exec").stat().st_mode) == 0o711


def test_prepare_keeps_an_existing_account(tmp_path):
    root = _root(tmp_path)
    uid, gid = os.getuid(), os.getgid()
    with open(root / "etc" / "passwd", "a") as f:
        f.write(f"dev:x:{uid}:{gid}:Dev:/home/dev:/bin/bash\n")
    with open(root / "etc" / "group", "a") as f:
        f.write(f"dev:x:{gid}:\n")
    agent = srv.prepare_agent(srv.Agent(uid, gid), str(root))
    assert (agent.name, agent.home) == ("dev", "/home/dev")
    assert len((root / "etc" / "passwd").read_text().splitlines()) == 2
    assert len((root / "etc" / "group").read_text().splitlines()) == 2


def test_prepare_avoids_a_taken_name(tmp_path):
    root = _root(tmp_path)
    with open(root / "etc" / "passwd", "a") as f:
        f.write("sandbox:x:4242:4242::/srv:/bin/sh\n")
    agent = srv.prepare_agent(srv.Agent(os.getuid(), os.getgid()), str(root))
    assert agent.name == f"sandbox{os.getuid()}"


# ---------------------------------------------------------------- the opener


@pytest.fixture
def opener():
    o = srv._Opener(SelfAgent())
    yield o
    o._stop()


def test_opener_reads_and_writes_through_the_helper(opener, tmp_path):
    target = tmp_path / "a" / "b.txt"
    fd = opener.open(str(target), "write", truncate=True)
    with os.fdopen(fd, "wb") as f:
        f.write(b"hello")
    assert opener._proc is not None  # a helper process did the open
    with os.fdopen(opener.open(str(target), "read"), "rb") as f:
        assert f.read() == b"hello"
    fd = opener.open(str(target), "write", truncate=False)  # offset writes keep the content
    with os.fdopen(fd, "wb") as f:
        f.seek(5)
        f.write(b"!")
    assert target.read_bytes() == b"hello!"


def test_opener_maps_errors(opener, tmp_path):
    with pytest.raises(FileNotFoundError):
        opener.open(str(tmp_path / "missing"), "read")
    with pytest.raises(IsADirectoryError):
        opener.open(str(tmp_path), "read")
    with pytest.raises(IsADirectoryError):
        opener.open(str(tmp_path), "write")
    if os.geteuid() != 0:  # root reads anything
        locked = tmp_path / "locked"
        locked.write_text("x")
        locked.chmod(0)
        with pytest.raises(PermissionError):
            opener.open(str(locked), "read")


def test_opener_restarts_a_stopped_helper(opener, tmp_path):
    (tmp_path / "f").write_text("x")
    os.close(opener.open(str(tmp_path / "f"), "read"))
    first = opener._proc
    assert first is not None
    first.kill()
    first.wait()
    with os.fdopen(opener.open(str(tmp_path / "f"), "read"), "rb") as f:
        assert f.read() == b"x"
    assert opener._proc is not None and opener._proc.pid != first.pid


def test_without_an_agent_the_server_opens_itself(tmp_path):
    o = srv._Opener(None)
    os.close(o.open(str(tmp_path / "x"), "write", truncate=True))
    assert o._proc is None


# ---------------------------------------------------------------- the routes


@pytest.fixture
def server(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    agent = SelfAgent(home=str(tmp_path / "home"))
    httpd = srv._Server(("127.0.0.1", 0), srv.make_handler(srv._Token(str(token_file)),
                                                           srv._Jobs(str(tmp_path / "jobs")), agent))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    client = httpx.Client(base_url=f"http://127.0.0.1:{httpd.server_address[1]}", headers={"x-api-key": TOKEN},
                          timeout=10)
    yield client, tmp_path
    client.close()
    httpd.shutdown()


def _run(client: httpx.Client, command: str, **extra) -> dict:
    data = client.post("/v1/exec", json={"command": command, "budget": 5, **extra}).json()
    while data.get("status") == "running":
        time.sleep(0.05)
        data = client.get(f"/v1/jobs/{data['job_id']}", params={"wait": 5}).json()
    return data


def test_info_names_the_agent_uid(server):
    client, _ = server
    assert client.get("/v1/info").json()["agent_uid"] == os.getuid()


def test_commands_get_the_agent_environment(server, monkeypatch):
    client, tmp_path = server
    monkeypatch.setenv("SANDBOX_PROBE", "1")
    out = _run(client, 'printf "%s|%s|%s" "$HOME" "$USER" "${SANDBOX_PROBE-unset}"')
    assert out["stdout"] == f"{tmp_path / 'home'}|sandbox|unset"


def test_as_image_runs_as_the_server(server, monkeypatch):
    client, _ = server
    monkeypatch.setenv("SANDBOX_PROBE", "1")
    assert _run(client, 'printf "%s" "${SANDBOX_PROBE-unset}"', **{"as": "image"})["stdout"] == "1"
    assert _run(client, 'printf "%s" "${SANDBOX_PROBE-unset}"', **{"as": "agent"})["stdout"] == "unset"
    assert client.post("/v1/exec", json={"command": "true", "as": "root"}).status_code == 400


def test_file_routes_go_through_the_opener(server):
    client, tmp_path = server
    path = str(tmp_path / "out" / "r.md")
    assert client.put("/v1/files", params={"path": path, "offset": 0}, content=b"abc").status_code == 200
    assert client.put("/v1/files", params={"path": path, "offset": 3}, content=b"def").status_code == 200
    got = client.get("/v1/files", params={"path": path})
    assert got.content == b"abcdef" and got.headers["X-File-Size"] == "6"
    assert client.get("/v1/files", params={"path": path}, headers={"Range": "bytes=2-3"}).content == b"cd"
    assert client.get("/v1/files", params={"path": str(tmp_path / "nope")}).json()["error"] == "not_found"
    assert client.get("/v1/files", params={"path": str(tmp_path)}).json()["error"] == "is_directory"


def test_opener_source_runs_standalone(tmp_path):
    """The helper is started as `python3 -c _OPENER_SOURCE <fd>`: check that protocol directly."""
    import subprocess
    import sys

    ours, theirs = socket.socketpair()
    proc = subprocess.Popen([sys.executable, "-c", srv._OPENER_SOURCE, str(theirs.fileno())],
                            pass_fds=[theirs.fileno()])
    theirs.close()
    try:
        ours.sendall(json.dumps({"path": str(tmp_path / "x"), "op": "write", "truncate": True}).encode() + b"\n")
        data, fds, _, _ = socket.recv_fds(ours, 4096, 1)
        assert data == b"{}\n" and len(fds) == 1
        os.close(fds[0])
        ours.sendall(json.dumps({"path": str(tmp_path / "nope"), "op": "read"}).encode() + b"\n")
        data, fds, _, _ = socket.recv_fds(ours, 4096, 1)
        assert json.loads(data) == {"errno": 2} and fds == []
    finally:
        ours.close()
        proc.wait(timeout=5)  # EOF on its socket ends it


def test_the_staging_directory_is_the_exec_transports():
    from langchain_digitalocean_microvm.transport.exec import AGENT_JOB_ROOT

    assert srv.EXEC_STAGING_ROOT == AGENT_JOB_ROOT

"""Tests for transport.exec.ExecTransport.

The MicroVM is FakeMicroVMClient, whose exec() runs argv as a real local
subprocess and enforces the API's limits (128 KiB per argument, 1 MiB body,
4 MiB output). So these tests run the transport's actual shell wrapper:
inline completion, detach-and-poll, timeout kill, chunked file transfer.
Paths live under tmp_path; the job directory too (`job_root`).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest
from fake_client import FakeMicroVMClient

from langchain_digitalocean_microvm.backend import MicroVMSandbox
from langchain_digitalocean_microvm.exceptions import MicroVMFileError
from langchain_digitalocean_microvm.models import MicroVMSize
from langchain_digitalocean_microvm.transport import exec as exec_module
from langchain_digitalocean_microvm.transport.base import TransportCredentials
from langchain_digitalocean_microvm.transport.errors import (
    TransportError,
    TransportFileNotFoundError,
    TransportIsADirectoryError,
    TransportPermissionError,
)
from langchain_digitalocean_microvm.transport.exec import (
    TIMEOUT_EXIT_CODE,
    AgentUser,
    ExecTransport,
    _parse_agent,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell required")


@pytest.fixture
def vm() -> tuple[FakeMicroVMClient, str]:
    client = FakeMicroVMClient()
    state = client.create(name="t", oci_ref="img", region="mkc1", size=MicroVMSize(1, 2048))
    client.get(state.id)  # settle to running
    return client, state.id


def connect(client: FakeMicroVMClient, microvm_id: str, tmp_path: Path, **kwargs) -> ExecTransport:
    transport = ExecTransport(
        client,  # type: ignore[arg-type]  # duck-typed double
        job_root=str(tmp_path / "jobs"),
        sleep=lambda s: time.sleep(min(s, 0.2)),
        **{"agent_user": False, **kwargs},
    )
    transport.connect(host=microvm_id, credentials=TransportCredentials(api_token="t"))
    return transport


def _gnu_grep() -> bool:
    import subprocess

    out = subprocess.run(["grep", "--version"], capture_output=True, text=True, check=False).stdout
    return out.startswith("grep (GNU grep)")


def jobs_left(tmp_path: Path) -> list[Path]:
    root = tmp_path / "jobs"
    return list(root.iterdir()) if root.exists() else []


def test_short_command_costs_one_exec_and_keeps_streams_apart(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path)
    result = t.run("echo out; echo err >&2; exit 3")
    assert (result.stdout, result.stderr, result.exit_code) == ("out\n", "err\n", 3)
    assert len(client.exec_calls) == 1
    assert jobs_left(tmp_path) == []  # job directory cleaned up


def test_quotes_heredocs_and_dollars_survive_unchanged(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path)
    command = "x='it'\"'\"'s'; cat <<'END'\n$HOME \"quoted\" `tick` $x\nEND\necho \"$x\""
    result = t.run(command)
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "$HOME \"quoted\" `tick` $x\nit's\n"


def test_slow_command_detaches_and_is_polled_to_completion(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path, inline_wait=1, poll_interval=0.2)
    result = t.run("sleep 2; echo done; echo late >&2", timeout=30)
    assert (result.stdout, result.stderr, result.exit_code) == ("done\n", "late\n", 0)
    assert len(client.exec_calls) >= 2  # start + at least one poll
    assert jobs_left(tmp_path) == []


def test_timeout_kills_the_job_and_returns_124(vm, tmp_path) -> None:
    client, vid = vm
    marker = tmp_path / "should-not-exist"
    t = connect(client, vid, tmp_path, inline_wait=1, poll_interval=0.2)
    result = t.run(f"echo started; sleep 5; touch {marker}", timeout=2)
    assert result.exit_code == TIMEOUT_EXIT_CODE
    assert "started" in result.stdout and "timed out after 2s" in result.stderr
    time.sleep(4)
    assert not marker.exists()  # the job really was killed
    assert jobs_left(tmp_path) == []


def test_payloads_are_split_into_args_under_the_kernel_limit(vm, tmp_path, monkeypatch) -> None:
    client, vid = vm
    monkeypatch.setattr(exec_module, "_ARG_CHARS", 1000)
    t = connect(client, vid, tmp_path)
    blob = "x" * 5000
    result = t.run(f"printf '%s' '{blob}' | wc -c")
    assert result.stdout.strip() == "5000"
    argv = client.exec_calls[-1][1]
    assert len(argv) > 4 and all(len(a) <= 1000 for a in argv[3:])


def test_command_too_large_for_one_request_is_uploaded_first(vm, tmp_path, monkeypatch) -> None:
    client, vid = vm
    monkeypatch.setattr(exec_module, "_PAYLOAD_CHARS", 100)
    t = connect(client, vid, tmp_path)
    result = t.run("echo " + "y" * 300 + " | wc -c")
    assert result.stdout.strip() == "301"
    assert len(client.exec_calls) == 2  # upload + run


def test_files_round_trip_in_chunks_without_breaking_api_limits(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path, write_chunk=4096, read_chunk=6000)
    data = os.urandom(20_000)
    target = tmp_path / "sub" / "dir" / "blob.bin"
    t.put_file(str(target), data)
    assert target.read_bytes() == data  # parent directories created
    assert t.get_file(str(target)) == data
    t.put_file(str(tmp_path / "empty"), b"")
    assert t.get_file(str(tmp_path / "empty")) == b""


def test_default_chunks_handle_a_large_file_in_few_requests(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path)
    data = os.urandom(1_500_000)
    before = len(client.exec_calls)
    t.put_file(str(tmp_path / "big"), data)  # every arg <= 128 KiB, body <= 1 MiB (enforced by the fake)
    assert t.get_file(str(tmp_path / "big")) == data
    assert len(client.exec_calls) - before <= 4


def test_file_errors_map_to_transport_errors(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path)
    with pytest.raises(TransportFileNotFoundError):
        t.get_file(str(tmp_path / "missing"))
    with pytest.raises(TransportIsADirectoryError, match="directory"):
        t.get_file(str(tmp_path))
    if os.geteuid() != 0:
        locked = tmp_path / "locked"
        locked.mkdir()
        (locked / "f").write_text("x")
        (locked / "f").chmod(0o400)
        with pytest.raises(TransportPermissionError):
            t.put_file(str(locked / "f"), b"y")


def test_truncated_output_is_flagged(vm, tmp_path) -> None:
    client, vid = vm
    t = connect(client, vid, tmp_path)
    result = t.run("head -c 5000000 /dev/zero | tr '\\0' a")
    assert "truncated" in result.stderr


def test_connect_to_a_missing_microvm_fails_clearly() -> None:
    with pytest.raises(TransportError, match="does not exist"):
        ExecTransport(FakeMicroVMClient()).connect(host="nope", credentials=TransportCredentials(api_token="t"))  # type: ignore[arg-type]


def test_base_sandbox_operations_work_over_exec(vm, tmp_path) -> None:
    """deepagents' generated ls/read/write/edit/grep scripts, run through the wrapper."""
    client, vid = vm
    sandbox = MicroVMSandbox(microvm_id=vid, transport=connect(client, vid, tmp_path))
    path = str(tmp_path / "notes.md")
    assert sandbox.write(path, "alpha\nbeta\n").error is None
    assert "beta" in sandbox.read(path).file_data["content"]
    assert sandbox.edit(path, "beta", "gamma").occurrences == 1
    assert any(entry["path"] == path for entry in sandbox.ls(str(tmp_path)).entries)
    if _gnu_grep():  # deepagents passes -Z (GNU: NUL separator; BSD/macOS: decompress)
        matches = sandbox.grep("gamma", path=str(tmp_path)).matches
        assert matches and matches[0]["path"] == path
    response = sandbox.execute(f"wc -l < {path}")
    assert response.exit_code == 0 and response.output.strip() == "2"


# ---------------------------------------------------------------- files through the file API


@pytest.fixture
def vm_files(vm) -> tuple[FakeMicroVMClient, str]:
    client, vid = vm
    client.file_transfer = True
    return client, vid


def test_files_use_the_file_api_when_the_team_has_it(vm_files, tmp_path) -> None:
    client, vid = vm_files
    t = connect(client, vid, tmp_path)
    data = os.urandom(300_000)
    t.put_file(str(tmp_path / "blob"), data)
    assert t.get_file(str(tmp_path / "blob")) == data
    assert [c[0] for c in client.file_calls] == ["PUT", "GET"] and client.exec_calls == []


def test_files_use_exec_without_the_feature_or_when_switched_off(vm_files, tmp_path) -> None:
    client, vid = vm_files
    connect(client, vid, tmp_path, file_api=False).put_file(str(tmp_path / "a"), b"x")
    client.file_transfer = False
    connect(client, vid, tmp_path).put_file(str(tmp_path / "b"), b"y")
    assert client.file_calls == [] and (tmp_path / "a").read_bytes() == b"x" and (tmp_path / "b").read_bytes() == b"y"


def test_a_missing_parent_directory_costs_one_exec(vm_files, tmp_path) -> None:
    client, vid = vm_files
    t = connect(client, vid, tmp_path)
    target = tmp_path / "sub" / "dir" / "blob"
    t.put_file(str(target), b"data")
    assert target.read_bytes() == b"data"
    assert len(client.exec_calls) == 1 and client.exec_calls[0][1][:2] == ["mkdir", "-p"]


def test_a_large_upload_goes_as_parts_that_one_exec_joins(vm_files, tmp_path) -> None:
    client, vid = vm_files
    t = connect(client, vid, tmp_path, file_part=4096)
    data = os.urandom(20_000)
    target = tmp_path / "joined"
    t.put_file(str(target), data)
    assert target.read_bytes() == data
    assert [c[0] for c in client.file_calls] == ["PUT"] * 5 and len(client.exec_calls) == 1
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "jobs") == ["joined"]  # parts and temp file removed


def test_a_file_over_the_api_cap_goes_through_exec(vm_files, tmp_path) -> None:
    client, vid = vm_files
    client.file_cap = 1000
    t = connect(client, vid, tmp_path, write_chunk=4096, read_chunk=6000)
    data = os.urandom(5000)
    t.put_file(str(tmp_path / "big"), data)
    assert t.get_file(str(tmp_path / "big")) == data


def test_file_errors_map_the_same_way_through_the_file_api(vm_files, tmp_path) -> None:
    client, vid = vm_files
    t = connect(client, vid, tmp_path)
    with pytest.raises(TransportFileNotFoundError):
        t.get_file(str(tmp_path / "missing"))
    with pytest.raises(TransportIsADirectoryError):  # the API answers 409; exec reports the directory
        t.get_file(str(tmp_path))
    with pytest.raises(TransportError, match="400"):
        t.put_file("relative/path", b"x")


def test_a_403_switches_the_transport_to_exec(vm_files, tmp_path, monkeypatch) -> None:
    client, vid = vm_files
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise MicroVMFileError(403, "missing scope")

    monkeypatch.setattr(client, "upload_file", refuse)
    t = connect(client, vid, tmp_path)
    t.put_file(str(tmp_path / "one"), b"1")
    t.put_file(str(tmp_path / "two"), b"2")
    assert len(calls) == 1 and (tmp_path / "one").read_bytes() == b"1" and (tmp_path / "two").read_bytes() == b"2"


# ---------------------------------------------------------------- agent user


def _left(root: Path) -> list[Path]:
    """Staging left behind, except downloaded copies (a later call's sweep removes those)."""
    return [p for p in root.iterdir() if not p.name.endswith(".dl")] if root.exists() else []


def _self_agent(tmp_path: Path) -> AgentUser:
    """An agent user that is this process's own user; `env` stands in for setpriv (which needs root)."""
    return AgentUser(os.getuid(), os.getgid(), "sandbox", str(tmp_path / "home"), ("SANDBOX_PROBE", "PORT"), ("env",))


def test_detection_reads_the_agent_user_from_the_microvm() -> None:
    root = "0\n1000:\nSANDBOX_AGENT_UID SANDBOX_TOKEN_FILE \n/usr/bin/setpriv\nsandbox:/home/sandbox\n"
    agent = _parse_agent(root)
    assert agent == AgentUser(1000, 1000, "sandbox", "/home/sandbox", ("SANDBOX_AGENT_UID", "SANDBOX_TOKEN_FILE", "PORT"))
    assert agent.prefix() == ["setpriv", "--reuid=1000", "--regid=1000", "--clear-groups", "--"]
    assert _parse_agent("0\n1000:2000\n\n/usr/bin/setpriv\n\n") == AgentUser(1000, 2000, unset=("PORT",))
    assert _parse_agent("1000\n1000:\n\n/usr/bin/setpriv\n\n") is None  # exec does not run as root
    assert _parse_agent("0\n:\n\n/usr/bin/setpriv\n\n") is None  # the image names no agent user
    with pytest.raises(TransportError, match="no setpriv"):
        _parse_agent("0\n1000:\n\n\n\n")


def test_connect_runs_one_detection_exec(vm, tmp_path) -> None:
    client, microvm_id = vm
    t = connect(client, microvm_id, tmp_path, agent_user=True)
    assert len(client.exec_calls) == 1 and t.agent_user is None  # not root here


def test_agent_commands_get_the_agent_environment(vm, tmp_path, monkeypatch) -> None:
    client, microvm_id = vm
    monkeypatch.setenv("SANDBOX_PROBE", "1")
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"))
    out = t.run('printf "%s|%s|%s" "$HOME" "$USER" "${SANDBOX_PROBE-unset}"')
    assert out.stdout == f"{tmp_path / 'home'}|sandbox|unset"
    assert t.run_as_image_user('printf "%s" "${SANDBOX_PROBE-unset}"').stdout == "1"
    assert not (tmp_path / "jobs").exists() and list((tmp_path / "ajobs").iterdir()) == []  # agent job root, cleaned


def test_agent_long_command_runs_from_its_own_file(vm, tmp_path) -> None:
    client, microvm_id = vm
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"))
    command = "true " + "x" * 150_000 + "\necho long-ok"  # over _INLINE_COMMAND_BYTES: written to <job>/cmd
    assert t.run(command).stdout == "long-ok\n"


@pytest.mark.parametrize("file_api", [True, False])
def test_agent_files_round_trip(vm, tmp_path, file_api) -> None:
    client, microvm_id = vm
    client.file_transfer = file_api
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"),
                file_api=file_api, file_part=4)
    target = tmp_path / "out" / "r.md"
    t.put_file(str(target), b"0123456789")  # three parts through the file API
    assert target.read_bytes() == b"0123456789"
    assert t.get_file(str(target)) == b"0123456789"
    t.put_file(str(target), b"")
    assert t.get_file(str(target)) == b""
    if file_api:
        owners = {v for k, v in client.upload_owners.items() if k.startswith(str(tmp_path / "ajobs"))}
        assert owners == {(os.getuid(), os.getgid(), "0600")}  # staging parts belong to the agent user
    assert _left(tmp_path / "ajobs") == []  # staging removed


@pytest.mark.parametrize("file_api", [True, False])
def test_agent_file_errors(vm, tmp_path, file_api) -> None:
    client, microvm_id = vm
    client.file_transfer = file_api
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"),
                file_api=file_api)
    with pytest.raises(TransportFileNotFoundError):
        t.get_file(str(tmp_path / "missing"))
    with pytest.raises(TransportIsADirectoryError):
        t.get_file(str(tmp_path))
    with pytest.raises(TransportIsADirectoryError):
        t.put_file(str(tmp_path), b"x")
    if os.geteuid() != 0:
        locked = tmp_path / "locked"
        locked.write_text("x")
        locked.chmod(0)
        with pytest.raises(TransportPermissionError):
            t.get_file(str(locked))
        with pytest.raises(TransportPermissionError):
            t.put_file(str(locked), b"y")
    assert _left(tmp_path / "ajobs") == []


def test_agent_download_refuses_a_copy_it_does_not_own(vm, tmp_path) -> None:
    """A staging copy replaced by a link to another file is not downloaded."""
    client, microvm_id = vm
    secret = tmp_path / "secret"
    secret.write_text("s")
    client.file_transfer = True
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"),
                file_api=True)
    src = tmp_path / "src"
    src.write_text("x")
    # the "agent" (here: a shell that replaces its copy with a symlink) swaps the copy before root checks it
    sneaky = AgentUser(os.getuid(), os.getgid(), switch=("sh", "-c", f'"$@"; ln -sf {secret} "$6"', "_"))
    t._agent = sneaky
    with pytest.raises(TransportError, match="exit code 125"):
        t.get_file(str(src))
    assert not [c for c in client.file_calls if c[0] == "GET"]  # never downloaded
    assert _left(tmp_path / "ajobs") == []


def test_agent_file_api_calls_per_file(vm, tmp_path) -> None:
    """With the staging directory in place (the server creates it), a small upload is one file API call and
    one exec call, and a download one exec call and one file API call."""
    client, microvm_id = vm
    client.file_transfer = True
    (tmp_path / "ajobs").mkdir()
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"),
                file_api=True)
    target = tmp_path / "f.txt"
    exec_before, files_before = len(client.exec_calls), len(client.file_calls)
    t.put_file(str(target), b"hello")
    assert (len(client.exec_calls) - exec_before, len(client.file_calls) - files_before) == (1, 1)
    exec_before, files_before = len(client.exec_calls), len(client.file_calls)
    assert t.get_file(str(target)) == b"hello"
    assert (len(client.exec_calls) - exec_before, len(client.file_calls) - files_before) == (1, 1)


def test_agent_sweep_removes_old_staging(vm, tmp_path) -> None:
    client, microvm_id = vm
    client.file_transfer = True
    root = tmp_path / "ajobs"
    old = root / "0123.dl"
    old.mkdir(parents=True)
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(root), file_api=True)
    (tmp_path / "f").write_bytes(b"x")
    t.get_file(str(tmp_path / "f"))
    assert not old.exists() and len(list(root.glob("*.dl"))) == 1  # the old copy swept, this one kept for later


def test_agent_download_over_the_file_api_limit_is_not_copied(vm, tmp_path) -> None:
    client, microvm_id = vm
    client.file_transfer = True
    t = connect(client, microvm_id, tmp_path, agent_user=_self_agent(tmp_path), agent_job_root=str(tmp_path / "ajobs"),
                file_api=True, file_api_max=4)
    (tmp_path / "big").write_bytes(b"0123456789")
    assert t.get_file(str(tmp_path / "big")) == b"0123456789"  # through exec
    assert not [c for c in client.file_calls if c[0] == "GET"]
    assert not list((tmp_path / "ajobs").glob("*.dl"))

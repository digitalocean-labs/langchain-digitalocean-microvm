"""Exec transport: run commands and move files through the MicroVMs exec API.

MicroVMs have no SSH and no inbound ports besides one HTTPS endpoint; the
only way to run something inside one is POST /v2/microvms/{id}/exec, which
runs argv (no shell) in the workload container within the limits on the
MicroVMs limits page: 40 s per command, 4 MiB of output and 1 MiB of request
body, under the DigitalOcean API's rate limits. This transport hides those
limits behind SandboxTransport:

- run(): every command goes through a small POSIX-sh wrapper that starts it
  in the background with stdout/stderr/exit code captured to files under
  /tmp/.microvm-exec/<job>/ (`job_root`), and waits up to `inline_wait`
  seconds (default 35, under the 40 s command limit). A command that finishes
  in time costs exactly ONE exec call and returns normally. One that does
  not keeps running detached; the transport then polls the job directory
  every `poll_interval` seconds until it finishes or `timeout` elapses, at
  which point the job is killed and exit code 124 is returned.
- put_file()/get_file(): through the file API (`PUT|GET /v2/microvms/{id}/files`)
  when the team has the `file_transfer` feature (except empty files), else base64
  through exec, in
  chunks sized to stay under the request and output limits (a file up to
  `read_chunk` bytes is read in one call). The file API moves one file of at most
  64 MiB per call; uploads above `file_part` bytes go as several part files that
  one exec call joins into the destination.

Payloads (the command text, file chunks) travel base64-encoded as separate
positional arguments after the script (`sh -c <script> _ <part> <part> ...`),
never inside the script string: exec runs argv directly, and Linux rejects
any single argument over 128 KiB (MAX_ARG_STRLEN), while the API caps the
whole request at 1 MiB. Commands run with bash when the image has it, else sh.

The command text is handed to that shell as an argument (`bash -c "$cmd"`),
not stored in the job directory, so a recursive grep inside the VM never
finds the command's own pattern on disk. Only a command too long for one
argument (> `_INLINE_COMMAND_BYTES`) is written to `<job>/cmd` first.

Agent user: when exec runs as root and the image sets $SANDBOX_AGENT_UID (as
the sandbox server reads it, see sandbox_server.py), `connect()` reads it
with one exec call and `run()` starts each command as that user with
`setpriv`, with the agent user's environment; job directories are then under
/var/lib/microvm-exec, owned by root. Files are read and written as the
agent user too: through exec under `setpriv`, or with the file API through a
staging file in a root-owned directory (an upload owned by the agent user
that it then copies into place; for a download, a copy the agent user makes,
which root moves out of the agent's reach and checks before downloading it).
`run_as_image_user()` runs a command without `setpriv`.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import posixpath
import secrets
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass

from langchain_digitalocean_microvm.client import DEFAULT_BASE_URL, MicroVMClient
from langchain_digitalocean_microvm.exceptions import (
    MicroVMClientError,
    MicroVMFileError,
    MicroVMNotFoundError,
)
from langchain_digitalocean_microvm.models import ExecResult
from langchain_digitalocean_microvm.transport.base import (
    SandboxTransport,
    TransportCredentials,
    TransportExecResult,
)
from langchain_digitalocean_microvm.transport.errors import (
    TransportError,
    TransportFileNotFoundError,
    TransportIsADirectoryError,
    TransportPermissionError,
)

logger = logging.getLogger(__name__)

JOB_ROOT = "/tmp/.microvm-exec"
AGENT_JOB_ROOT = "/var/lib/microvm-exec"  # job and staging directories when commands run as an agent user
DETACHED = "__MICROVM_EXEC_DETACHED__"
PENDING = "__MICROVM_EXEC_PENDING__"
TIMEOUT_EXIT_CODE = 124
_EXIT_NOT_FOUND = 44
_EXIT_PERMISSION = 45
_EXIT_IS_DIR = 47
_EXIT_TOO_LARGE = 46
_ARG_CHARS = 96_000  # per positional argument: well under MAX_ARG_STRLEN (131072)
_PAYLOAD_CHARS = 880_000  # base64 chars per exec request: under the API's 1 MiB body limit
_INLINE_COMMAND_BYTES = 100_000  # decoded command run as `sh -c <cmd>`: one argv element, so < 128 KiB
FILE_PART = 8 * 1024 * 1024  # bytes per file API call
FILE_API_MAX = 64 * 1024 * 1024  # the file API's limit per file (MicroVMs limits page)
_TRUNCATED_NOTE = "[output truncated by the MicroVM exec API at 4 MiB]"

_PICK_SHELL = 'if command -v bash >/dev/null 2>&1; then __sh=bash; else __sh=sh; fi'

# Prints: the user exec runs as; $SANDBOX_AGENT_UID:$SANDBOX_AGENT_GID; the names of the SANDBOX_*
# variables; setpriv's path (or nothing); the agent user's passwd name and home (or nothing).
_DETECT_AGENT = (
    'id -u; printf "%s:%s\\n" "${SANDBOX_AGENT_UID-}" "${SANDBOX_AGENT_GID-}"; '
    "env | sed -n 's/^\\(SANDBOX_[A-Za-z0-9_]*\\)=.*/\\1/p' | tr '\\n' ' '; echo; "
    "command -v setpriv || echo; "
    '[ -n "${SANDBOX_AGENT_UID-}" ] && getent passwd "$SANDBOX_AGENT_UID" 2>/dev/null | cut -d: -f1,6; true'
)


@dataclass(frozen=True)
class AgentUser:
    """The user `run()` starts commands as, read from the MicroVM (see the module docstring)."""

    uid: int
    gid: int
    name: str = "sandbox"
    home: str = "/home/sandbox"
    unset: tuple[str, ...] = ()  # variables removed from a command's environment
    switch: tuple[str, ...] = ()  # the command that changes user; () means setpriv to uid/gid

    def prefix(self) -> list[str]:
        """argv prefix that runs the rest as this user."""
        return list(self.switch) or ["setpriv", f"--reuid={self.uid}", f"--regid={self.gid}", "--clear-groups", "--"]

    def env_prefix(self) -> list[str]:
        """`prefix()` plus the agent user's environment (as the sandbox server sets it)."""
        unset = [arg for name in self.unset for arg in ("-u", name)]
        return [*self.prefix(), "env", *unset, f"HOME={self.home}", f"USER={self.name}", f"LOGNAME={self.name}"]


def _parse_agent(stdout: str) -> AgentUser | None:
    lines = stdout.split("\n")
    lines += [""] * (5 - len(lines))
    uid_now, ids, names, setpriv, account = (line.strip() for line in lines[:5])
    raw_uid, _, raw_gid = ids.partition(":")
    if uid_now != "0" or not raw_uid:
        return None
    uid = int(raw_uid)
    gid = int(raw_gid or uid)
    if not setpriv:
        raise TransportError("the image sets SANDBOX_AGENT_UID but has no setpriv (util-linux) to run commands "
                             "as that user")
    name, _, home = account.partition(":")
    unset = (*names.split(), "PORT")
    return AgentUser(uid, gid, name or "sandbox", home or "/home/sandbox", unset)


class _FileApiUnavailable(Exception):
    """The file API cannot serve this call; the caller falls back to exec."""


def _split_args(encoded: str) -> list[str]:
    return [encoded[i : i + _ARG_CHARS] for i in range(0, len(encoded), _ARG_CHARS)] or [""]


def _wrapper(d: str, job: str, mode: str, wait: int, agent: AgentUser | None = None) -> str:
    """Shell script (run via `sh -c`) that starts a job and waits up to `wait` seconds for it.

    `d` is the job directory. `mode`:
      "arg"      -- base64 command in the positional args; run as `sh -c "$cmd"`
      "file"     -- base64 command in the positional args; written to $d/cmd first
      "uploaded" -- $d/cmd already exists (uploaded with put_file)
    With `agent`, the command runs as that user; the job directory stays root's (mode 0711, its
    output files 0600) and only $d/cmd is given to the agent user.
    """
    as_agent = shlex.join(agent.env_prefix()) + " " if agent is not None else ""
    if mode == "arg":
        prepare = "__cmd=$(printf '%s' \"$@\" | base64 -d) || exit 125"
        launch = f'{as_agent}$__sh -c "$__cmd"'
    elif mode == "file":
        prepare = "printf '%s' \"$@\" | base64 -d > \"$d/cmd\" || exit 125"
        launch = f'{as_agent}$__sh "$d/cmd"'
    else:
        prepare = ""
        launch = f'{as_agent}$__sh "$d/cmd"'
    if agent is not None:
        setup = ('mkdir -p "$d" && chmod 711 "$(dirname "$d")" "$d" || exit 125\numask 077\n'
                 + (f'{prepare}\n' if prepare else "")
                 + (f'chown {agent.uid}:{agent.gid} "$d/cmd" || exit 125' if mode != "arg" else ""))
    else:
        setup = f'mkdir -p "$d" || exit 125\n{prepare}'
    return f"""d={d}
{setup}
{_PICK_SHELL}
set -m 2>/dev/null  # job control: the job gets its own process group, so a timeout can kill all of it
( {launch} > "$d/out" 2> "$d/err" < /dev/null; echo $? > "$d/rc.tmp"; mv "$d/rc.tmp" "$d/rc" ) > /dev/null 2>&1 < /dev/null &
echo $! > "$d/pid"
set +m 2>/dev/null  # the group exists now; without job control the shell prints no "Done" notices
__start=$(date +%s)
while [ ! -f "$d/rc" ]; do
  if [ $(( $(date +%s) - __start )) -ge {wait} ]; then echo '{DETACHED} {job}'; exit 0; fi
  sleep 0.05 2>/dev/null || sleep 1
done
cat "$d/out"; cat "$d/err" >&2; __rc=$(cat "$d/rc"); rm -rf "$d"; exit "$__rc"
"""


def _collect(d: str) -> str:
    return (
        f'd={d}; if [ -f "$d/rc" ]; then cat "$d/out"; cat "$d/err" >&2; __rc=$(cat "$d/rc"); '
        f'rm -rf "$d"; exit "$__rc"; else echo \'{PENDING}\'; fi'
    )


def _kill(d: str) -> str:
    # Kill the job's process group (it leads one, see `set -m` in _wrapper); fall
    # back to the pid and its direct children when job control was unavailable.
    return (
        f'd={d}; if [ -f "$d/pid" ]; then p=$(cat "$d/pid"); '
        f'kill -TERM -"$p" 2>/dev/null || {{ pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; }}; sleep 1; '
        f'kill -KILL -"$p" 2>/dev/null || {{ pkill -KILL -P "$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; }}; fi; '
        f'cat "$d/out" 2>/dev/null; cat "$d/err" >&2 2>/dev/null; rm -rf "$d"; exit 0'
    )


class ExecTransport(SandboxTransport):
    """SandboxTransport over the MicroVMs exec API. `connect(host=<microvm id>)`."""

    def __init__(
        self,
        client: MicroVMClient | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        inline_wait: float = 35.0,
        poll_interval: float = 3.0,
        write_chunk: int = 640 * 1024,
        read_chunk: int = 2 * 1024 * 1024,
        file_api: bool | None = None,
        file_part: int = FILE_PART,
        file_api_max: int = FILE_API_MAX,
        job_root: str = JOB_ROOT,
        agent_job_root: str = AGENT_JOB_ROOT,
        agent_user: AgentUser | None | bool = True,
        job_id: Callable[[], str] = lambda: secrets.token_hex(8),
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """`client` and the timing/job-id hooks are test seams; production code passes nothing.

        `agent_user`: True reads it from the MicroVM on connect, False or None runs every command as
        the image's user, an AgentUser uses that one (tests)."""
        self._client = client
        self._owns_client = client is None
        self._base_url = base_url
        self._inline_wait = inline_wait
        self._poll_interval = poll_interval
        self._write_chunk = write_chunk
        self._read_chunk = read_chunk
        self._file_api = file_api  # None: on when GET /microvms/options lists `file_transfer` as enabled
        self._file_part = file_part
        self._file_api_max = file_api_max
        self._job_root = job_root.rstrip("/")
        self._agent_job_root = agent_job_root.rstrip("/")
        self._detect_agent = agent_user is True
        self._agent: AgentUser | None = agent_user if isinstance(agent_user, AgentUser) else None
        self._job_id = job_id
        self._sleep = sleep
        self._monotonic = monotonic
        self._microvm_id: str | None = None

    # ------------------------------------------------------------------ connection

    def connect(
        self,
        *,
        host: str,
        port: int = 0,
        credentials: TransportCredentials,
        timeout: float | None = None,
    ) -> None:
        if self._client is None:
            if not credentials.api_token:
                raise TransportError("ExecTransport needs credentials.api_token (a microvm:update-scoped token)")
            self._client = MicroVMClient(credentials.api_token, base_url=self._base_url, max_retries=6)
        try:
            self._client.get(host)
        except MicroVMNotFoundError as exc:
            raise TransportError(f"MicroVM {host} does not exist") from exc
        except MicroVMClientError as exc:
            raise TransportError(f"Could not reach the MicroVMs API for {host}: {exc}") from exc
        self._microvm_id = host
        if self._detect_agent:
            self._agent = _parse_agent(self._exec(["sh", "-c", _DETECT_AGENT]).stdout)

    @property
    def agent_user(self) -> AgentUser | None:
        """The user commands run as when it is not the image's own (see the module docstring)."""
        return self._agent

    def close(self) -> None:
        self._microvm_id = None
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    @property
    def is_connected(self) -> bool:
        return self._microvm_id is not None

    # ------------------------------------------------------------------ commands

    def run(self, command: str, *, timeout: float | None = None) -> TransportExecResult:
        return self._run(command, timeout, self._agent)

    def run_as_image_user(self, command: str, *, timeout: float | None = None) -> TransportExecResult:
        return self._run(command, timeout, None)

    def _run(self, command: str, timeout: float | None, agent: AgentUser | None) -> TransportExecResult:
        job = self._job_id()
        d = f"{self._agent_job_root if self._agent is not None else self._job_root}/{job}"
        started = self._monotonic()
        wait = self._inline_wait if timeout is None else min(self._inline_wait, timeout)
        raw = command.encode()
        encoded = base64.b64encode(raw).decode()
        seconds = max(1, int(wait))
        if len(encoded) > _PAYLOAD_CHARS:
            self._put_file_as_image_user(f"{d}/cmd", raw)
            argv = ["sh", "-c", _wrapper(d, job, "uploaded", seconds, agent)]
        else:
            mode = "arg" if len(raw) <= _INLINE_COMMAND_BYTES else "file"
            argv = ["sh", "-c", _wrapper(d, job, mode, seconds, agent), "_", *_split_args(encoded)]
        result = self._exec(argv)
        if result.stdout.strip() != f"{DETACHED} {job}":
            return self._to_transport(result)

        logger.info("Command still running after %ss; polling it as a job", wait)
        while True:
            if timeout is not None and self._monotonic() - started >= timeout:
                partial = self._exec(["sh", "-c", _kill(d)])
                stderr = (partial.stderr + "\n" if partial.stderr else "") + f"[timed out after {timeout:g}s]"
                return TransportExecResult(stdout=partial.stdout, stderr=stderr, exit_code=TIMEOUT_EXIT_CODE)
            self._sleep(self._poll_interval)
            result = self._exec(["sh", "-c", _collect(d)])
            if result.stdout.strip() != PENDING:
                return self._to_transport(result)

    # ------------------------------------------------------------------ files

    def _use_file_api(self) -> bool:
        if self._file_api is None:
            try:
                features = self._client.options().get("features") or [] if self._client is not None else []
            except MicroVMClientError:
                features = []
            self._file_api = any(
                isinstance(f, dict) and f.get("name") == "file_transfer" and f.get("enabled") for f in features
            )
        return self._file_api

    def put_file(self, path: str, content: bytes) -> None:
        agent = self._agent
        if agent is None:
            self._put_file_as_image_user(path, content)
            return
        if content and self._use_file_api():  # an empty file goes through exec
            try:
                self._put_file_api_as_agent(path, content, agent)
                return
            except _FileApiUnavailable:
                pass
        self._put_file_exec(path, content, agent.prefix())

    def get_file(self, path: str) -> bytes:
        agent = self._agent
        if self._use_file_api():
            try:
                return self._get_file_api(path) if agent is None else self._get_file_api_as_agent(path, agent)
            except _FileApiUnavailable:
                pass
        return self._get_file_exec(path, agent.prefix() if agent is not None else [])

    def _put_file_as_image_user(self, path: str, content: bytes) -> None:
        if content and self._use_file_api():  # an empty file goes through exec
            try:
                self._put_file_api(path, content)
                return
            except _FileApiUnavailable:
                pass
        self._put_file_exec(path, content)

    def _staging(self, suffix: str) -> str:
        return f"{self._agent_job_root}/{self._job_id()}.{suffix}"

    def _sweep(self) -> str:
        """Shell that removes staging entries left over from earlier calls (older than 10 minutes)."""
        root = shlex.quote(self._agent_job_root)
        return (f"find {root} -maxdepth 1 \\( -name '*.dl' -o -name '*.up-*' \\) -mmin +10 "
                f"-exec rm -rf {{}} + 2>/dev/null; ")

    def _put_file_api_as_agent(self, path: str, content: bytes, agent: AgentUser) -> None:
        # The parts go to the root-owned staging directory (the sandbox server creates it), owned by the
        # agent user; the agent user then writes the destination from them, so its permissions decide.
        stem = self._staging("up")
        size = self._file_part
        parts = [f"{stem}-{i}" for i in range(max(1, (len(content) + size - 1) // size))]
        try:
            for i, name in enumerate(parts):
                self._api_upload(name, content[i * size : (i + 1) * size], mode="0600", owner=(agent.uid, agent.gid))
            write = (
                f'dest=$1; shift; mkdir -p "$(dirname "$dest")" 2>/dev/null; '
                f'[ -d "$(dirname "$dest")" ] || exit {_EXIT_NOT_FOUND}; [ -d "$dest" ] && exit {_EXIT_IS_DIR}; '
                f'[ ! -e "$dest" ] || [ -w "$dest" ] || exit {_EXIT_PERMISSION}; cat "$@" > "$dest"'
            )
            script = (f'{shlex.join(agent.prefix())} sh -c {shlex.quote(write)} _ "$@"; rc=$?; shift; rm -f "$@"; '
                      f'{self._sweep()}exit $rc')
            self._raise_for_file_error(self._exec(["sh", "-c", script, "_", path, *parts]), path, "write")
        except BaseException:
            with contextlib.suppress(Exception):
                self._exec(["rm", "-f", *parts])
            raise

    def _get_file_api_as_agent(self, path: str, agent: AgentUser) -> bytes:
        # The agent user copies the file into a directory of its own; root moves the copy to a directory
        # the agent user cannot reach and checks it is a regular file of the agent user's before downloading.
        # A file over the file API's limit is not copied (exec reads it instead). The downloaded copy is
        # removed by a later call's sweep, so a download costs one exec call.
        s, r = self._staging("s"), self._staging("dl")
        read = (
            f'[ -e "$1" ] || exit {_EXIT_NOT_FOUND}; [ -d "$1" ] && exit {_EXIT_IS_DIR}; '
            f'[ -r "$1" ] || exit {_EXIT_PERMISSION}; [ "$(wc -c < "$1")" -le {self._file_api_max} ] || exit {_EXIT_TOO_LARGE}; '
            f'cat "$1" > "$2"'
        )
        script = (
            f'{self._sweep()}s={shlex.quote(s)}; r={shlex.quote(r)}; '
            f'mkdir -p "$(dirname "$s")" && chmod 711 "$(dirname "$s")" && mkdir -m 700 "$r" "$s" '
            f'&& chown {agent.uid}:{agent.gid} "$s" || exit 125; '
            f'{shlex.join(agent.prefix())} sh -c {shlex.quote(read)} _ "$1" "$s/f"; rc=$?; '
            f'if [ "$rc" = 0 ]; then mv "$s/f" "$r/f" && [ -f "$r/f" ] && [ ! -L "$r/f" ] '
            f'&& [ "$(ls -ln "$r/f" | awk \'{{print $3}}\')" = {agent.uid} ] || rc=125; fi; '
            f'rm -rf "$s"; [ "$rc" = 0 ] || rm -rf "$r"; exit $rc'
        )
        result = self._exec(["sh", "-c", script, "_", path])
        if result.exit_code == _EXIT_TOO_LARGE:
            raise _FileApiUnavailable
        self._raise_for_file_error(result, path, "read")
        return self._get_file_api(f"{r}/f")

    def _file_api_error(self, exc: MicroVMFileError, path: str, verb: str) -> Exception:
        """The transport error for a failed file API call, or `_FileApiUnavailable` to fall back to exec."""
        if exc.status_code == 404:
            return TransportFileNotFoundError(f"cannot {verb} {path}: no such file or directory")
        if exc.status_code == 403:  # a missing scope, the feature, or access to this file in the container
            logger.info("The file API answered 403 (%s); using exec for files in this transport", exc.message)
            self._file_api = False
            return _FileApiUnavailable()
        if exc.status_code in (409, 413):  # a directory, a symlink, a MicroVM without the file API, a file over the cap
            return _FileApiUnavailable()
        return TransportError(f"cannot {verb} {path}: {exc}")

    def _api_upload(self, path: str, data: bytes, *, mode: str | None = None,
                    owner: tuple[int, int] | None = None) -> None:
        client, microvm_id = self._client, self._microvm_id
        if client is None or microvm_id is None:
            raise TransportError("ExecTransport is not connected")
        uid, gid = owner if owner is not None else (None, None)
        for attempt in (1, 2):
            try:
                client.upload_file(microvm_id, path, data, mode=mode, uid=uid, gid=gid)
                return
            except MicroVMFileError as exc:
                if exc.status_code == 404 and attempt == 1:  # the parent directory is missing
                    made = self._exec(["mkdir", "-p", posixpath.dirname(path) or "/"])
                    if made.exit_code == 0:
                        continue
                raise self._file_api_error(exc, path, "write") from exc
            except MicroVMClientError as exc:
                raise TransportError(f"cannot write {path}: {exc}") from exc

    def _put_file_api(self, path: str, content: bytes) -> None:
        if len(content) <= self._file_part:
            self._api_upload(path, content)
            return
        stem = f"{path}.part-{self._job_id()}"
        parts = [f"{stem}-{i}" for i in range((len(content) + self._file_part - 1) // self._file_part)]
        try:
            for i, name in enumerate(parts):
                self._api_upload(name, content[i * self._file_part : (i + 1) * self._file_part])
            join = 'dest=$1; shift; tmp="$dest.tmp-$$"; cat "$@" > "$tmp" && mv "$tmp" "$dest"; rc=$?; rm -f "$@" "$tmp"; exit $rc'
            self._raise_for_file_error(self._exec(["sh", "-c", join, "_", path, *parts]), path, "write")
        except BaseException:
            with contextlib.suppress(Exception):
                self._exec(["rm", "-f", *parts])
            raise

    def _get_file_api(self, path: str) -> bytes:
        client, microvm_id = self._client, self._microvm_id
        if client is None or microvm_id is None:
            raise TransportError("ExecTransport is not connected")
        try:
            return client.download_file(microvm_id, path)
        except MicroVMFileError as exc:
            raise self._file_api_error(exc, path, "read") from exc
        except MicroVMClientError as exc:
            raise TransportError(f"cannot read {path}: {exc}") from exc

    def _put_file_exec(self, path: str, content: bytes, prefix: list[str] | None = None) -> None:
        quoted = shlex.quote(path)
        chunks = [content[i : i + self._write_chunk] for i in range(0, len(content), self._write_chunk)] or [b""]
        for index, chunk in enumerate(chunks):
            encoded = base64.b64encode(chunk).decode()
            redirect = ">" if index == 0 else ">>"
            prepare = (
                f'mkdir -p "$(dirname {quoted})" 2>/dev/null; [ -d "$(dirname {quoted})" ] || exit {_EXIT_NOT_FOUND}; '
                f'[ ! -e {quoted} ] || [ -w {quoted} ] || exit {_EXIT_PERMISSION}; '
                if index == 0
                else ""
            )
            script = f"{prepare}printf '%s' \"$@\" | base64 -d {redirect} {quoted}"
            argv = [*(prefix or []), "sh", "-c", script, "_", *_split_args(encoded)]
            self._raise_for_file_error(self._exec(argv), path, "write")

    def _get_file_exec(self, path: str, prefix: list[str] | None = None) -> bytes:
        quoted = shlex.quote(path)
        head = (
            f"[ -e {quoted} ] || exit {_EXIT_NOT_FOUND}; [ -d {quoted} ] && exit {_EXIT_IS_DIR}; "
            f"[ -r {quoted} ] || exit {_EXIT_PERMISSION}; "
            f"__n=$(wc -c < {quoted} | tr -d ' '); echo \"$__n\"; "
            f'if [ "$__n" -le {self._read_chunk} ]; then base64 < {quoted}; fi'
        )
        first = self._exec([*(prefix or []), "sh", "-c", head])
        self._raise_for_file_error(first, path, "read")
        size_line, _, rest = first.stdout.partition("\n")
        try:
            size = int(size_line.strip())
        except ValueError as exc:
            raise TransportError(f"Unexpected size output reading {path}: {size_line!r}") from exc
        if size <= self._read_chunk:
            return base64.b64decode(rest)
        data = bytearray()
        blocks = (size + self._read_chunk - 1) // self._read_chunk
        for block in range(blocks):
            script = f"dd if={quoted} bs={self._read_chunk} skip={block} count=1 2>/dev/null | base64"
            part = self._exec([*(prefix or []), "sh", "-c", script])
            self._raise_for_file_error(part, path, "read")
            data += base64.b64decode(part.stdout)
        return bytes(data)

    # ------------------------------------------------------------------ internals

    def _exec(self, argv: list[str]) -> ExecResult:
        if self._client is None or self._microvm_id is None:
            raise TransportError("ExecTransport is not connected")
        try:
            return self._client.exec(self._microvm_id, argv)
        except MicroVMClientError as exc:
            raise TransportError(f"exec in MicroVM {self._microvm_id} failed: {exc}") from exc

    @staticmethod
    def _to_transport(result: ExecResult) -> TransportExecResult:
        stderr = result.stderr
        if result.truncated:
            stderr = f"{stderr}\n{_TRUNCATED_NOTE}" if stderr else _TRUNCATED_NOTE
        return TransportExecResult(stdout=result.stdout, stderr=stderr, exit_code=result.exit_code)

    @staticmethod
    def _raise_for_file_error(result: ExecResult, path: str, verb: str) -> None:
        if result.exit_code == 0:
            return
        detail = (result.stderr or result.stdout).strip()
        if result.exit_code == _EXIT_NOT_FOUND:
            raise TransportFileNotFoundError(f"cannot {verb} {path}: no such file or directory")
        if result.exit_code == _EXIT_PERMISSION or "Permission denied" in detail:
            raise TransportPermissionError(f"cannot {verb} {path}: permission denied")
        if result.exit_code == _EXIT_IS_DIR or "Is a directory" in detail:
            raise TransportIsADirectoryError(f"cannot {verb} {path}: is a directory")
        raise TransportError(f"cannot {verb} {path}: exit code {result.exit_code}: {detail}")

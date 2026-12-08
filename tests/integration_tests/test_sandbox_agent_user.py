"""The agent user on a real MicroVM: agent commands and files as uid 1000, the server and its token root's.

Marked `live` and deselected by default:

    uv run pytest -m live -q tests/integration_tests/test_sandbox_agent_user.py

Needs DO_MICROVM_API_TOKEN, DO_MICROVM_ACCESS_TOKEN and a DO_MICROVM_IMAGE built by
scripts/build_sandbox_image.py (agent uid 1000). Creates one MicroVM, reaches it through both
transports, builds one template and one clone from it, and deletes all of them.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from langchain_digitalocean_microvm import MicroVMConfig, MicroVMLifecycle
from langchain_digitalocean_microvm.backend import MicroVMSandbox
from langchain_digitalocean_microvm.transport.base import TransportCredentials
from langchain_digitalocean_microvm.transport.exec import ExecTransport

pytestmark = pytest.mark.live

TOKEN_FILE = "/var/lib/microvm-sandbox/token"


def _load_dotenv() -> None:
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if env_file.exists():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)


@pytest.fixture(scope="module")
def world() -> Iterator[tuple[MicroVMLifecycle, MicroVMConfig, MicroVMSandbox, MicroVMSandbox]]:
    _load_dotenv()
    config = MicroVMConfig.from_env()
    if config.transport != "endpoint" or not config.api_token or not config.access_token or not config.image:
        pytest.skip("needs DO_MICROVM_TRANSPORT=endpoint, DO_MICROVM_API_TOKEN, DO_MICROVM_ACCESS_TOKEN, DO_MICROVM_IMAGE")
    lifecycle = MicroVMLifecycle(config)
    sandbox_id = f"agent-user-{uuid.uuid4().hex[:8]}"
    endpoint = lifecycle.get_or_create(sandbox_id=sandbox_id)
    exec_transport = ExecTransport(file_api=True)
    exec_transport.connect(host=endpoint.id, credentials=TransportCredentials(api_token=config.api_token))
    exec_backend = MicroVMSandbox(microvm_id=endpoint.id, transport=exec_transport)
    try:
        assert not endpoint.transport.uses_fallback  # type: ignore[attr-defined]
        yield lifecycle, config, endpoint, exec_backend
    finally:
        exec_transport.close()
        lifecycle.delete(sandbox_id=sandbox_id)


@pytest.fixture(params=["endpoint", "exec"])
def backend(world, request) -> MicroVMSandbox:
    return world[2] if request.param == "endpoint" else world[3]


def test_commands_run_as_the_agent_user(backend) -> None:
    out = backend.execute('id -u; id -g; id -G; printf "%s %s\\n" "$HOME" "$USER"; env | grep -c "^SANDBOX_" || true')
    assert out.exit_code == 0, out.output
    assert out.output.split("\n")[:5] == ["1000", "1000", "1000", "/home/sandbox sandbox", "0"]


def test_the_token_and_the_server_are_out_of_reach(backend) -> None:
    assert backend.execute(f"cat {TOKEN_FILE}").exit_code != 0
    assert backend.execute("kill -9 1").exit_code != 0
    assert backend.execute("cat /proc/1/environ").exit_code != 0
    assert backend.download_files([TOKEN_FILE])[0].error is not None
    assert backend.upload_files([(TOKEN_FILE, b"x")])[0].error is not None
    assert backend.upload_files([("/usr/local/bin/python3", b"x")])[0].error is not None
    assert backend.execute("mv /usr /usr2").exit_code != 0


def test_the_agent_writes_its_own_paths(backend) -> None:
    name = f"/report-{uuid.uuid4().hex[:6]}.md"
    assert backend.write(name, "hi").error is None
    assert backend.execute(f"stat -c %u {name}").output.strip() == "1000"
    assert backend.upload_files([(f"/outputs{name}", b"ok")])[0].error is None
    assert backend.download_files([f"/outputs{name}"])[0].content == b"ok"
    assert backend.execute("mkdir -p /large_tool_results/x && touch /tmp/t && echo ok").output.strip() == "ok"


def test_pip_installs_for_the_agent_user(world) -> None:
    out = world[2].execute("pip install --quiet --no-cache-dir six 2>&1 | grep -v notice; python3 -c 'import six; print(six.__file__)'",
                           timeout=300)
    assert "/home/sandbox/.local/" in out.output, out.output


def test_template_setup_runs_as_the_image_user(world) -> None:
    lifecycle = world[0]
    template = lifecycle.build_template(
        f"agent-user-{uuid.uuid4().hex[:6]}",
        setup=["apt-get update -qq && apt-get install -y -qq jq >/dev/null", "id -u > /setup-uid"],
    )
    clone_id = f"agent-user-clone-{uuid.uuid4().hex[:6]}"
    try:
        clone = lifecycle.get_or_create(sandbox_id=clone_id, template=template)
        assert clone.execute("cat /setup-uid").output.strip() == "0"
        assert clone.execute("echo '{\"a\": 1}' | jq .a").output.strip() == "1"
        assert clone.execute("id -u").output.strip() == "1000"
        assert clone.execute("apt-get install -y -qq tree").exit_code != 0
    finally:
        lifecycle.delete(sandbox_id=clone_id)
        lifecycle.delete_template(template)

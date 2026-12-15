# Scripts

Run the scripts from the repository root. Python scripts run with `uv run python scripts/<name>.py` and read the
repository's `.env`, with variables already set in the shell taking precedence (`DO_MICROVM_*` variables, see
[`_env.py`](_env.py); `check_setup.py` and `setup_examples.py`: any variable). Each script's docstring (or header
comment) describes its options in full; `--help` lists them.

The **Live** column says whether a script calls the DigitalOcean API. Scripts that create MicroVMs, checkpoints or
Action Gateway endpoints delete what they created in a `finally` block. `bench.py` and the smoke tests except
`smoke_exec.py` and `smoke_action_gateway.py` refuse to start while MicroVMs of their namespace
(`DO_MICROVM_NAMESPACE`) exist.

## Setup

| Script | Live | What it does |
|---|---|---|
| [`check_setup.py`](check_setup.py) | read-only; `--deep`: yes | Says, per example, what is ready and what is missing: the control token, the team's MicroVM limit and usage, the model key, the Action Gateway token, the variables each example reads. Creates nothing, prints no secret. `--offline` checks the variables only; `--deep` also sends one-token model requests, calls one read-only action through a throwaway Action Gateway endpoint, and creates, uses, pauses and deletes one throwaway MicroVM. `--examples 01,05` limits the check. |
| [`setup_examples.py`](setup_examples.py) | yes | The write side of `check_setup.py`: sets up what the examples need for a real run, step by step, and writes `.env` (mode 0600). Without `--examples`, the common base (tokens, model key, sandbox image, room on the team); `--examples NN` adds each example's own steps (images, Action Gateway actor, demo repository, droplet, broker URL). Each step checks first and changes something only when it is missing or refused, so the script can be run again. `--dry-run` runs the read-only checks only. The full run needs a terminal. |

## Images

| Script | Live | What it does |
|---|---|---|
| [`build_sandbox_image.py`](build_sandbox_image.py) | registry | Builds the sandbox image (`python:3.12-slim` pinned by digest, with the package's sandbox server as the entrypoint on port 8080 and agent commands as uid 1000) and pushes it to a registry with `crane`, without Docker. The tag is a hash of the base digest and the configuration, so a rebuild reproduces it. Prints the reference to set as `DO_MICROVM_IMAGE`. Needs `DO_REGISTRY_TOKEN`. |

The agent-host images are built by [`images/agent-host/build_image.py`](../images/agent-host/build_image.py).

## Clean-up

| Script | Live | What it does |
|---|---|---|
| [`delete_all.py`](delete_all.py) | yes | Deletes the MicroVMs and checkpoints you created with this package in one namespace, and marks their rows destroyed in the gateway store. Dry run unless `--yes`; with `--yes` it asks you to type `delete` (without a terminal it needs `--force`). Sandbox templates are kept unless `--include-templates`. `--all-owners` and `--all-namespaces` widen the selection to other users and namespaces on the team. |
| [`gc_microvms.py`](gc_microvms.py) | yes | Deletes stale agent hosts, subagent and thread sandboxes, and warm-start checkpoints that outlive a running gateway: hosts unused for `--ttl`, sandboxes unused for `--sandbox-ttl`, MicroVMs no store row describes older than `--orphan-ttl`, failed or old golden checkpoints. Marks store rows whose MicroVM no longer exists. Dry run unless `--yes`; can run from cron. |

## Checks

| Script | Live | What it does |
|---|---|---|
| [`check.sh`](check.sh) | no | The checks a pull request needs: ruff, pyright, the wording gate, a secret scan of the full history (when `gitleaks` is installed) and the unit tests in local mode. `--quick` skips the unit tests. Needs no credentials. |
| [`grep_gate.sh`](grep_gate.sh) | no | Wording gate, also run as the `hygiene` check in CI: fails on dates, release-stage words, planning labels and unresolved notes in tracked and untracked (not ignored) files. Patterns in an untracked `.grep_gate_extra` (one regular expression per line, or the file `GREP_GATE_EXTRA` names) are added. |

## Live smoke tests

Each one drives real MicroVMs through the same code paths the package uses and writes its results to
`~/.langchain_digitalocean_microvm/probe/<date>/` (the Action Gateway test to `outputs/live/`).

| Script | What it checks |
|---|---|
| [`smoke_exec.py`](smoke_exec.py) | `MicroVMLifecycle` with `ExecTransport` on one MicroVM: seed files, `execute`, deepagents file operations, a 1.5 MB round trip, a command that outlives the inline wait, a timeout that kills the command, pause and resume with the filesystem intact, delete. |
| [`smoke_endpoint.py`](smoke_endpoint.py) | `MicroVMLifecycle` with `EndpointTransport` (at most two MicroVMs): large chunked files, paged command output, a long command run as a job exactly once, 100 small commands and the control-plane calls they cost, pause and resume, a template and a clone of it. `--fallback-image` checks the fallback to exec. |
| [`smoke_agent_host.py`](smoke_agent_host.py) | One agent host (`DO_MICROVM_AGENT_IMAGE`) behind an embedded `SubAgentGateway`, driven through the LangGraph SDK: launch, check, result, update, cancel, the endpoint refusing requests without both credentials, artifacts listed and fetched before and after a pause, 410 once the host is deleted. |
| [`smoke_lifecycle.py`](smoke_lifecycle.py) | Host lifecycle: the gateway pauses and then deletes a host after `release_after` and keeps answering from its cache; the sweeper (`gc_microvms.py`) deletes a host that no store row describes. |
| [`smoke_subagents.py`](smoke_subagents.py) | Subagent sandboxes with a scripted model (no model key): two subagents, each in its own MicroVM, a file passed between them, pause and resume across two turns, then the sweeper plans and deletes both. |
| [`smoke_per_task.py`](smoke_per_task.py) | Per-task subagent sandboxes (`subagents.PerTask`) with a scripted model: `when_done="delete"`, then `when_done="pause"` with `max_sessions=2` (two parallel tasks in separate MicroVMs, a third key refused), and a second turn that resumes the same MicroVM by key. |
| [`smoke_action_gateway.py`](smoke_action_gateway.py) | Action Gateway tools for a supervisor: creates one `microvm-ag-*` endpoint, searches its tools, runs an allowed action (with the connect link when the actor has no connection yet) and an `ask` action whose approval interrupt you answer at the terminal. Needs `DO_ACTION_GATEWAY_TOKEN` and `DO_ACTION_GATEWAY_ACTOR_ID`. |

## Probes and benchmark

| Script | What it does |
|---|---|
| [`probe_api.py`](probe_api.py) | Records what the MicroVMs API does where the design depends on it: options and limits, create latency, which headers reach the container through the endpoint, exec output shape, idle and auto-pause behaviour, pause and resume, checkpoints and clones, list filters and delete. `--fixtures` re-records the API responses the unit tests replay (`tests/unit_tests/fixtures/microvm_api/`). Output is redacted: no tokens, no header values other than the probe's own, no identities. |
| [`probe_endpoint.py`](probe_endpoint.py) | Records what a MicroVM's HTTPS endpoint does as a data plane (E1-E10), with its own minimal in-VM server: hostname and readiness, forwarded headers, request timeouts, upload and download limits, streaming, latency and concurrency, HTTP/2, pause, checkpoint and auto-resume, bootstrap over exec, auth failure modes. `--fixtures` writes scrubbed responses for the transport tests; `--edge-timeouts` runs only the timeout sequence. |
| [`bench.py`](bench.py) | Times the primitives the package builds on, `--runs` times each: an API round trip, create, endpoint and exec calls, pause, resume, delete, template build and clone. Results depend on where the client runs; name the machine with `--client-label`. Deletes only what it created. |

## Helper

| File | What it is |
|---|---|
| [`_env.py`](_env.py) | Shared settings loading for the Python scripts: reads the repository's `.env` (or the file `--env-file` names), with `DO_MICROVM_*` variables set in the shell taking precedence, and the check that stops a live script while MicroVMs of its namespace exist. Returns values, never prints them. |

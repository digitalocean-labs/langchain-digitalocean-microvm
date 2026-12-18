# Changelog

## 0.4.0

**Changed**

- `MicroVMClient.create`: the error for an `environment` on a create from a checkpoint says why the client sends none (processes restored from the checkpoint keep the environment they started with).
- Lock file: uvicorn 0.56.0, fastmcp 4.2.7.

**Fixed**

- `EndpointTransport` installs the sandbox server over exec when nothing listens on the HTTP port. The endpoint's 503 for that case carries `x-envoy-upstream-service-time`, which the transport read as another program answering on the port, so it used the exec API instead.

**Removed**

- `EgressPolicy.for_image`: a policy is sent as given for an image in DigitalOcean Container Registry, without `api.digitalocean.com` added to its rules.
- The one-credential-per-host check in `EgressPolicy`: a host can have several credentials with different path prefixes.

## 0.3.0

**Added**

- Agent commands in sandboxes run as an unprivileged user. When the sandbox server runs as root and the image's environment sets `SANDBOX_AGENT_UID`, commands and file operations run as that user, the server's token and processes are out of its reach, and `/` is mode 1777 so agents keep writing the absolute paths they choose. `ExecTransport` does the same with `setpriv`. `scripts/build_sandbox_image.py` sets `SANDBOX_AGENT_UID=1000` (`--agent-uid N`, `--agent-uid none`); rebuild the image to get it. Images without the variable run as their own user.
- `MicroVMSandbox.execute_as_image_user()` and `SandboxTransport.run_as_image_user()`: run a command as the image's own user. `build_template` runs its `setup` commands this way, so a template can install system packages.
- `MicroVMClient.upload_file(..., uid=, gid=)`: the uploaded file's owner.
- The sandbox server's `/v1/exec` accepts `"as": "image"`, and `/v1/info` reports `agent_uid` (protocol 2, unchanged).
- `MicroVMClient.upload_file` and `download_file` (`PUT|GET /v2/microvms/{id}/files`) and `MicroVMFileError`. `ExecTransport` uses them for files when the team's options list `file_transfer` as enabled, and falls back to base64 over exec otherwise (`ExecTransport(file_api=False)` forces it). Uploads above 8 MiB go as part files joined by one exec call.
- `MicroVMConfig.agent_tracing` (`DO_MICROVM_AGENT_TRACING`): copies the supervisor's `LANGSMITH_*` variables into each agent host. The gateway sets `conversation_id`, `parent_thread_id`, `task_thread_id` and `subagent` in the `config.metadata` of each run it forwards for a deepagents supervisor, so the supervisor's and its subagents' traces form one LangSmith thread.
- Example 12: on MicroVMs, each specialist's host gets the model key as an outbound credential for the inference endpoint (its environment holds a placeholder).
- `HostSpec.egress` and `MicroVMConfig.agent_egress` (`DO_MICROVM_AGENT_EGRESS`, `DO_MICROVM_AGENT_EGRESS_CREDENTIALS`): the outbound policy of agent hosts. A credential for the inference endpoint keeps the model key out of a host. Warm start includes the policy in the golden checkpoint's name.
- Example 04's researcher host on a MicroVM gets the model key as an outbound credential.
- `EgressPolicy`: the outbound policy of a MicroVM (allowed destinations and credentials the platform adds to HTTPS requests). Set it with `MicroVMConfig.egress` (`DO_MICROVM_EGRESS`, `DO_MICROVM_EGRESS_CREDENTIALS`), `get_or_create(..., egress=...)`, `build_template(..., egress=...)`, the deepagents-code provider's `egress` option, or `MicroVMClient.create(..., egress_policy=...)`.
- For an image in DigitalOcean Container Registry, a deny-default policy also allows `api.digitalocean.com`.

**Changed**

- Agent hosts and subagent sandboxes are no longer labelled experimental in the README, the examples and `pyproject.toml`. The README states what subagent sandboxes depend on: deepagents internals, checked by a contract test for the supported deepagents range.
- Lock files: langchain 1.6.0, langchain-core 1.9.4, langgraph 1.3.2, langchain-anthropic 1.9.0; deepagents 0.7.49 in `images/agent-host` (pinned) and example 12's images, 0.7.46 in the package's lock on Python 3.11 and 3.14 (deepagents-code 0.2.17 pins it on 3.14; on 3.12 and 3.13 deepagents-code 0.1.88 pins 0.7.30).
- `.env.example` is in two parts: the package's variables (the three required ones first, then the optional ones by feature) and the examples' variables. The README's Configuration section names the required variables.
- With the image `scripts/build_sandbox_image.py` builds, agent commands cannot install system packages; `pip install` installs into the agent user's `~/.local`. Put system packages in the image or in a template's `setup`. Templates built from an earlier image are not reused (their name includes the image reference).
- `ExecTransport` writes an empty file through exec.
- `ExecTransport`'s default `inline_wait` is 35 s, under the 40 s command limit on the MicroVMs limits page. A command that runs longer is polled as a detached job.
- `build_template` creates a second checkpoint when the first ends `CHECKPOINT_FAILED`, and its error names the service's `failure_reason`.
- Every example README's Quick run and the README's "Try it without a DigitalOcean account" start with `git clone` and `uv sync --all-extras`.
- The local-mode Quick run of examples 01, 03, 04 and 08 to 12 starts with the setup it needs: `uv sync --all-extras`, `.env` and a model key (DigitalOcean Serverless Inference or Anthropic), with the models the key needs access to.
- The Quick run of examples 08 to 11 is split into terminal #1 (setup, pre-flight, the live dashboard) and terminal #2 (the run), and names `check_setup.py` and `setup_examples.py` for a real run.

**Security**

- orjson is out of the dependency tree: it has unpatched vulnerabilities (CVE-2026-111182, CVE-2026-111186, CVE-2026-111189, CVE-2026-120505, CVE-2026-120506; [Trail of Bits advisory](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/)). The package requires `langsmith>=0.16.11`, and the `agent-host` extra `langgraph-cli[inmem]>=0.5.1` and `langgraph-sdk>=0.4.16`: these releases depend on meteorjson, the advisory's fork with the fixes. The lock files (the package's, `images/agent-host` and example 12's two images) resolve without orjson, and CI fails when one of them contains it. Rebuild agent-host images to pick this up.

**Fixed**

- Agent hosts: the gateway answers `POST /threads/search` by `ids`, with `select` and `extract`, from the same source as `GET /threads/{tid}`. The async-subagent check of deepagents 0.7.45 and later reads a task's thread this way, and got HTTP 405 from the gateway.
- Agent hosts: a host whose task waits for a human (its run ended in an `interrupt()`) is no longer deleted after `release_after` or evicted at the MicroVM limit, which lost the waiting thread and its interrupt; `paused_ttl` still applies.

## 0.2.2

Supports `deepagents>=0.7.0,<0.8.0`. No API changes; the READMEs of the examples are reorganised.

**Changed**

- Every example README says how to turn on LangSmith tracing and where to read the traces (<https://smith.langchain.com>, the project named in `LANGSMITH_PROJECT`).
- Every example README's setup block ends with `check_setup.py --examples NN`; examples 01, 05, 06, 07 and 08 list their `.env` variables in a `.env` block.
- Examples 03, 04 and 07 say how to open their `langgraph dev` server in Studio and agent-chat-ui, as 08 to 11 do.
- Examples 01, 05, 06, 07, 08 and 11 have a "Run (local mode)" and a "Run (real MicroVMs)" section, as 03, 09, 10 and 12 do. Example 11's real-MicroVMs section lists the commands.

## 0.2.1

Supports `deepagents>=0.7.0,<0.8.0`. No API changes.

**Changed**

- The READMEs show the setup and tour commands (`setup_examples.py`, `check_setup.py`, `tour.py`, `delete_all.py`) as code blocks, including the clean-up notes of examples 02, 09, 10 and 11 and CONTRIBUTING.md. `examples/README.md` has a "Real sessions" section with the check, setup, run and clean-up commands. Examples 04, 08, 09, 10, 11 and 12 show the runs that need several terminals as one block with a comment per terminal. Each example's README starts with a "Quick run" block, and the `.env` variables of examples 09, 10 and 12 are shown as `.env` blocks. The table in `examples/README.md` has one line per cell. In examples 09, 10 and 11 the LangSmith variables are a `.env` block with the trace notes as bullets, and example 09's droplet setup is a list. Example 12's LangSmith, endpoint clean-up and host-pausing notes are lists. The table's minimum for examples 07 to 10 is the peak, as `check_setup.py` reports it.
- `examples/tour.py` runs example 11 with its live dashboard by default (about 2 minutes): on macOS the dashboard opens in a new Terminal or iTerm window and stays open after the run, elsewhere or with `--same-terminal` it runs full screen in this terminal. The output ends with the gateway audit and the report's path. `--full` adds examples 01, 03, 06 and 10.
- The dashboards of examples 08, 09, 10 and 11 say in their header what the run is about, and their bottom panel is titled "MicroVM lifecycle (cloned, resumed, paused, deleted)".
- Action Gateway: the client sends an endpoint's calls to the `mcp_url` host only when it is an `https` host on `do-ai.run` or `do-ai-test.run`. With `DO_ACTION_GATEWAY_DATA_URL` (or `data_url=`) set, every call goes to that host and the `mcp_url` is not checked.

**Fixed**

- `scripts/check_setup.py`: the per-example table's first column is as wide as the longest example label.

## 0.2.0

Supports `deepagents>=0.7.0,<0.8.0`. The Action Gateway tools use endpoints (breaking: names below); `scripts/setup_examples.py` sets up and checks the examples' real runs.

**Breaking**

- Action Gateway tools use endpoints instead of sessions: `ActionGateway` creates an endpoint with its tools and policy (`POST /v2/action-gateway/endpoints`) and calls it with `X-Endpoint-Id` on the data plane the endpoint's `mcp_url` names (an `https` host on `do-ai.run`; `DO_ACTION_GATEWAY_DATA_URL` or `data_url=` overrides). Renamed: `session_prefix=` to `endpoint_prefix=`, `session_id` to `endpoint_id`, `SESSION_PREFIX` to `ENDPOINT_PREFIX`, `ActionGatewayClient.list_sessions` / `delete_session` to `list_endpoints` / `delete_endpoint`, and `GatewayClient.create_session` / `delete_session` to `create_endpoint` / `delete_endpoint` (custom clients must rename them). `LocalActionGatewayClient` follows.

**Added**

- `scripts/setup_examples.py [--examples 09,07]`: sets up what the selected examples need for a real run, step by step, and runs `check_setup.py` for them at the end. Without `--examples`, the common base: the MicroVMs control and access tokens, the model access key, the sandbox image and room on the team (examples 01, 03, 05, 06, 08, 10 and 11). Per example: 09 the Action Gateway token and actor, the public demo repository (`gh`), the droplet (`setup_droplet.py`) and `prepare.py --clean`; 12 the same incident steps, plus `DO_MICROVM_HOST_MODE=microvm`, the commander's and the specialists' images (built with `build_image.py --spec`, and checked against their sources by the content hash their tag carries) and the broker URL (the tunnel command is printed, the URL asked for); 04 `DO_MICROVM_HOST_MODE=microvm` and the default agent-host image (`DO_MICROVM_AGENT_IMAGE`, checked against its sources the same way); 02 the `dcode` CLI; 07 the optional Tavily key. It lists the commands it needs, asks for each token that is missing or refused (input hidden), checks it and writes it to `.env` (mode 0600); a DigitalOcean token with scopes the setup does not need (Full Access, Read Only, extra scopes) is reported, and a pasted one is saved only if you confirm. `--dry-run` runs only read-only checks of what is set (tokens, team limit, image manifest; for 09 and 12 the actor's DigitalOcean and GitHub connections, the repository and the droplet's health; for 12 the broker URL (one GET: a name that does not resolve, no answer or a 530 fails; any other answer passes); for 04 and 12 the agent-host images against their sources; for 12 the `microvm-ag-*` endpoints left by earlier runs) and exits 0 when they pass.

**Changed**

- Examples 09 and 12: the incident's droplet is named `checkout-svc` and its snapshot `checkout-svc-snapshot` (`incident_common/world.py`, `setup_droplet.py`); the snapshot's name does not say which state it holds, so the Infra Analyst picks it by its date. A droplet and snapshot created with the earlier names keep them until `setup_droplet.py --cleanup` and a new setup.
- `setup_droplet.py --deploy-bad` and `--verify-restore` exit with a message to run the setup first when its state file is missing. The example 12 README lists the setup step before `--deploy-bad`; the READMEs of examples 09, 10 and 11 say the first run builds the template when `prepare.py` was not run.
- Tool slugs need no version: the package sends a slug without `@version` as it is, and `name@version` pins one. The examples' policies and tool lists name tools without a version.
- `scripts/check_setup.py --deep` calls one read-only action through a throwaway `microvm-ag-check-*` endpoint and deletes it.
- `scripts/smoke_action_gateway.py --slug-version` is optional (default: no pin).
- `scripts/grep_gate.sh` reads extra patterns from an untracked `.grep_gate_extra` (or `GREP_GATE_EXTRA`) and checks them in addition to its built-in ones.
- Example 12's broker logs the arguments, the exception type and the last call frames when a gateway call raises, so a 502 "needs the relay's gateway actor to connect an account first" can be traced to the call that raised it.
- Example 12's relay logs one `settle` event when it stops reading an incident whose specialists' hosts were still awake: `paused` (every host read as paused) or `limit` (the read window ended first), with each role's tile status and `since`.
- Example 12's broker calls a read-only role's action with `ActionGateway.request` and sends it again once, after 3 s, when the gateway answers `Not connected`. The specialist receives the answer's text, where an interrupt outside a graph used to end in a 502.

**Fixed**

- `scripts/setup_examples.py`: before it asks to replace the demo repository's commits, it checks that the `gh` login can push to the repository, and a failed push shows git's reason. A rebuild that does not happen (no push access, a confirmation that does not match, a failed push) keeps a repository that passes its check, and the run continues. A step the run does not reach because an earlier one did not finish (the droplet, the final `check_setup.py`) is reported as skipped, with the step that stopped it, and added to the to-do list.
- Example 12 approvals page: one log read per incident at a time, and a gateway or decision row already shown is not added again. An approval whose decision is in flight keeps its buttons disabled through redraws; they are enabled again only when the decision was refused or failed.
- Example 12 relay: an incident read between its commander's host coming up and the thread being created answers with status `starting` (`GET /incidents/<id>`) or a 409 (a message), not a 500.
- Example 12 relay: when the commander's host answer to a decision is lost (the connection drops), the relay reads the sub-agent's task again. If the host took the decision, the decision stands and its run id is returned; if the approval still waits, `POST /incidents/<id>/decision` answers 502 and the approval is offered again (the broker returns its recorded outcome, so a second decision runs nothing again).

## 0.1.0

First release. Supports `deepagents>=0.7.0,<0.8.0`.

**Sandboxes**

- `MicroVMSandbox` (a deepagents `BaseSandbox`) and `MicroVMLifecycle`: get-or-create, seed, pause, resume, delete.
- Transports (`DO_MICROVM_TRANSPORT`): `endpoint` (the default; commands and files over the MicroVM's HTTPS endpoint, needs an access token), `exec` (the MicroVMs exec API) and `local` (a local directory, no credentials).
- Sandbox templates (`build_template`, `TemplateCache`): prepare a sandbox once, checkpoint it and clone new sandboxes from it.
- `ThreadSandboxes`: one sandbox per conversation thread, paused after each run.
- `DO_MICROVM_NAMESPACE` and owner tags keep one user's or deployment's MicroVMs apart on a shared team; `scripts/delete_all.py` and `scripts/gc_microvms.py` clean up only what you created.

**Subagents and agent hosts** (experimental)

- One MicroVM per synchronous subagent, per thread or per task.
- Async subagents in MicroVM agent hosts behind an embedded Agent Protocol gateway (the `[agent-host]` extra), including runs that pause for a human (`interrupt()`).

**Integrations**

- `dcode --sandbox microvm`: a Deep Agents Code sandbox provider.
- Action Gateway tools for a supervisor agent (`integrations.action_gateway`): an allow / ask / deny `ActionPolicy` (loadable from YAML), where `ask` becomes a LangGraph interrupt a human approves or denies, and an in-memory local gateway that needs no credentials.

**Examples and scripts**

- Twelve examples in `examples/`, from one agent in one MicroVM to an incident-response team; 01, 04, 05 and 07 port labs of the LangChain Deep Agents course.
- `examples/tour.py` runs examples in local mode; `scripts/check_setup.py` reports what each example still needs.

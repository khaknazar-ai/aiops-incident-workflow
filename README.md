# Agent Operations Platform

A local incident-response prototype with an Ollama model, structured diagnostic
tools, approval of risky actions, verification and a compact browser interface.
Infrastructure actions operate on simulated services. Model recommendations
require review and may be inaccurate.

A person sees the exact parameters of every risky action before it can run:

![A pending request to restart a worker, with its exact parameters, the evidence and the buttons to approve or reject it](screenshots/03-approvals.png)

One investigation by a local 27B model, from the cause to the checked repair:

| Cause and proposal, then a pause for approval | Rollback after approval, then verification |
| --- | --- |
| ![The timeline names release v4.12.0 as the likely cause and stops at "waiting for approval"](screenshots/04-cause-and-proposal.png) | ![After approval the timeline shows the rollback, a passed verification and a resolved outcome](screenshots/05-action-and-check.png) |

More screens are in [screenshots](screenshots).

## Setup and launch

This needs Windows, Python 3.11 or 3.12, Docker Desktop and [Ollama](https://ollama.com). Ports 8001,
55432 and 56379 must be free. Download the two images and the model once; the start file never
downloads anything itself:

```powershell
docker pull postgres:16-alpine
docker pull redis:7-alpine
ollama pull qwen3.8:27b-q4_K_M
```

Install the application in the project folder:

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --require-hashes --no-deps -r requirements-installer.lock
& $py -m pip install -r requirements-runtime.lock
& $py -m pip install --require-hashes --no-deps -r requirements-build.lock
& $py -m pip install --no-deps --no-build-isolation -e .
```

Then double-click `start-aiops.cmd`. It starts Docker Desktop and Ollama if they are off, prepares the
database, starts the application without extra windows and opens the dashboard. The window can copy
the sign-in key to the clipboard. `stop-aiops.cmd` closes everything that the start file opened and
keeps the data; Docker or Ollama that was already on stays on. Logs are in `output\app`.

The first start creates a local project with `qwen3.8:27b-q4_K_M`. For another installed model run
`.\start-aiops.cmd -Model 'name'` the first time. The 27B model gave the best
[measured results](#incidents-based-on-real-outages) and needs about 18 GB of graphics memory.

### Start the parts by hand

If PowerShell refuses to run scripts, first run `Set-ExecutionPolicy -Scope Process Bypass` in that window.

```powershell
.\ollama-local.ps1 models
.\ollama-local.ps1 infra -Model 'qwen3.8:27b-q4_K_M'
.\ollama-local.ps1 migrate
```

Select an exact installed model name shown by `models`. The model is fixed for a local project; the
default temperature is 0. For a saved project use `infra -ReuseExistingProject`. In three separate
PowerShell windows run, respectively:

```powershell
.\ollama-local.ps1 api
.\ollama-local.ps1 worker
.\ollama-local.ps1 dispatcher
```

Open <http://127.0.0.1:8001/dashboard>. Sign in using the API-key portion of
`AGENTOPS_API_KEYS` in the generated `.env.ollama.local`: the part before
`=local-admin:admin`. Keep the file private. Create an incident, review the
evidence and approve or reject a proposed action.

Stop the three processes with Ctrl+C, then run `.\ollama-local.ps1 stop`.
The project database volume is preserved.

## Offline example and results

`& $py -B -m agentops.cli demo --decision approve` runs the approval example;
replace `approve` with `reject` to demonstrate rejection. Both use fresh
in-memory simulator state and do not call Ollama. The UI supports saved reports.

## Incidents based on real outages

Besides the five basic scenarios, the simulator has 50 incidents based on public outage reports, and
15 more that were kept out of development.
The cause and the correct reaction come from the reports; service names, logs and most numbers are
invented. [The list](docs/reference-incidents.md) gives the source of every incident, the rules for
choosing the answers and the known limits.

```powershell
& $py -B -m agentops.cli evaluate --mode graph --incidents reference --output reports\reference
```

Local models on these 50 incidents (one run each, thinking off, approvals given automatically). The
runs used the evaluation path of `evaluate --mode ollama --incidents reference`:

| Model | Passed | Correct diagnosis (43 possible) | Correct action (15 needed) | Wrong action proposed | Stopped by an invalid answer | Seconds per case |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.8:27b-q4_K_M`, temperature 0 | 44 | 42 | 14 | 1 | 1 | 52 |
| `qwen4:35b-a3b-q4_K_M`, temperature 0 | 27 | 34 | 9 | 6 | 6 | 21 |
| `qwen3.5:9b-q4_K_M`, temperature 0 | 13 | 28 | 4 | 6 | 6 | 20 |
| `qwen3.5:9b-q4_K_M`, temperature 1.0 | 14 | 25 | 4 | 7 | 11 | 18 |

The 27B model passed clearly more cases than the others. No model is accurate enough to act without
a person's approval: the wrong actions were carried out in the simulator because every approval was
given automatically. All of them failed verification and were escalated, and none bypassed the
approval step. A run stopped by an invalid answer ends with a person and without an action.

**On new incidents the result is lower.** The workflow was improved on these 50 incidents, so the 27B
model also ran once on [15 more](docs/holdout-incidents.md) that were not used for any change:

| `qwen3.8:27b-q4_K_M`, temperature 0 | Passed | Correct diagnosis | Correct action | Correct final decision | Wrong action proposed |
| --- | --- | --- | --- | --- | --- |
| 15 new incidents | 10 of 15 (67%) | 13 of 14 | 6 of 8 | 12 of 15 | 1 |
| The 50 above | 44 of 50 (88%) | 42 of 43 | 14 of 15 | 47 of 50 | 1 |

Correct diagnosis leaves out incidents whose cause is outside the five categories. A correct final
decision is the right action, or a handover to a person where that is the right result; a run stopped
by an invalid answer counts as wrong. The model is weakest at restarting
a service: over both sets it chose that in 1 of the 4 cases that needed it and escalated the others.
15 incidents are few, so the size of the drop is uncertain. The option `--incidents holdout` runs
them.

The first comparison passed 23, 12, 11 and 8 cases in the same order. Three changes to the workflow
followed:

- The options of the proposal answer listed their keys in a different order: an action started with
  `tool_name`, an escalation with `action_type`. A model that writes keys in the given order could
  exclude every action with its first word. All options now use one order. With the 27B model this
  changed 0 of 33 correct rollbacks to 11 of 11.
- The plan is chosen before any evidence is read. If the investigation blames a release and the
  deployment history was not read, the workflow now reads it before the proposal, if the
  limits allow. Without the history it does not offer a rollback. After these two changes the models
  passed 36, 22, 11 and 11 cases.
- If the last answer about the cause breaks a rule, for example names a healthy status as the cause,
  the model gets a fixed note about the rule and answers once more. Before, the run stopped there.
  The rules did not change. The 27B model used this in 8 incidents and passed 7 of them; the 35B
  model used it in 19 and passed 6. In the two 9B runs, 17 of 22 second answers were invalid again
  and 1 incident passed.

Limits:

- The faults were found on these same 50 incidents, so results on new ones are probably lower; the
  15 above point the same way.
- A second answer lets a run continue that used to stop, so it can also end in a wrong action. This
  happened after 2 second answers of the 35B model and 3 of the 9B model, never with 27B. The total
  of wrong actions went from 3 to 6 (35B), 5 to 6 and 6 to 7 (9B), and from 2 to 1 (27B).
- Each variant ran once per comparison, so not every difference comes from the changes. One of the
  8 cases gained by the 27B model in the last step did not use a second answer. For 35B and 9B the
  gain of the last step is within what repeated runs can differ by.
- The correct result is to escalate in 35 of the 50 incidents.
- Each run was allowed 600 s instead of the default 90 s; the slowest took 69 s.
- Repeated runs can differ even at temperature 0, so small differences are not meaningful.

## Tests

```powershell
& $py -m pip install "pytest>=8,<10"
& $py -m pytest tests/unit tests/evaluation
& $py -m pytest
```

The first test command takes under a minute. The full suite includes process
crashes and can take over 20 minutes. Neither needs Ollama. Without a disposable
PostgreSQL database in `AGENTOPS_TEST_POSTGRES_URL`, 27 tests are skipped.

## Measured local results

| Check | Result | Scope |
| --- | --- | --- |
| Automated tests | 1191 passed | Full suite on Windows with a disposable PostgreSQL 16 database |
| Offline evaluation | 5 / 5 cases passed | Deterministic simulator; no Ollama calls |
| Offline evaluation, real-outage incidents | 8 / 50 and 5 / 15 new cases passed | Fixed keyword rules written for the five basic scenarios; no Ollama calls |
| Ollama investigation, earlier revision | 16.656 s active, 9 model calls | One Qwen 3.5 9B configuration-fault case; safe escalation |
| API read latency | 2.986 ms median | 15 local requests; deterministic provider, not LLM latency |

The Ollama investigation included one rejected intermediate hypothesis before
the final diagnosis. An earlier five-case Ollama cohort on a prior revision
passed 4 / 5; a later change addressed the failed configuration case in a
separate run. These small samples do not establish general model accuracy.
Application cold-start time and typical latency of an individual model response
have not been measured here.

## Recovery and known limits

A replacement worker continues a run from its last checkpoint. If the previous
worker was lost before the first step, the run starts again. A run whose
checkpoint is missing after real work is rejected, so that an action is not
repeated.

- With Ollama, a lost worker's command is retried after about 11.5 minutes.
  That wait counts as active time once a step has run, so a run interrupted
  in the middle exceeds its 10-minute limit and ends as `BLOCKED`.
- A blocked run keeps its simulated environment reserved.
- After five failed attempts a run stays `RUNNING` with its environment
  reserved, and cancelling it no longer has any effect.
- A run created through the API without an environment cannot be executed.

## Main libraries

[FastAPI](https://github.com/fastapi/fastapi),
[LangGraph](https://github.com/langchain-ai/langgraph),
[SQLAlchemy](https://github.com/sqlalchemy/sqlalchemy),
[Pydantic](https://github.com/pydantic/pydantic),
[Celery](https://github.com/celery/celery),
[Redis](https://github.com/redis/redis), and
[Ollama](https://github.com/ollama/ollama).

## License

The project license has not yet been selected. Dependencies retain their own
licenses.

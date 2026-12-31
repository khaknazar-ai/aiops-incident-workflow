# Incidents kept out of development

The workflow was changed three times after its faults showed up in the
[50 reference incidents](reference-incidents.md). A result on those incidents can therefore be too
good. These 15 incidents check that. None of them was used to change the workflow.

## How they were made

- They follow public reports about other outages. The
  [rules for the answers](reference-incidents.md#how-the-answers-were-chosen) are the same, and so is
  what is taken from a report and what is invented.
- A separate review compared them with the reports before any model run. No expected answer
  changed. Three descriptions contradicted the report or themselves, or allowed a second answer;
  they were corrected, as were smaller faults.
- The texts and answers were then fixed, and the 27B model ran once on all 15. Nothing was changed
  after that run: not the incidents, the answers, the scoring rules or the workflow.

## Result of `qwen3.8:27b-q4_K_M`, temperature 0

| | These 15 | The 50 reference incidents |
| --- | --- | --- |
| Passed | 10 (67%) | 44 (88%) |
| Correct diagnosis, `unknown` left out | 13 of 14 | 42 of 43 |
| Correct action where one was needed | 6 of 8 | 14 of 15 |
| Correct final decision, an action or a person | 12 of 15 | 47 of 50 |
| Wrong action proposed | 1 | 1 |
| Stopped by an invalid answer | 0 | 1 |
| Seconds per case | 53 | 52 |

A run stopped by an invalid answer counts as a wrong final decision. Both runs had thinking off, gave
approvals automatically and allowed 600 s per incident instead of the default 90 s; the slowest took
69 s. Between them the workflow got one small fix for runs that use up their time during a second
answer, which none of these runs did.

The result is lower. With 15 cases the difference can still be chance (Fisher's exact test, two-sided,
p = 0.11), but results on new incidents are probably a little lower than on the 50.

- Over both sets the model chose `restart_service` in 1 of the 4 cases that needed it. It found the
  cause and then handed the incident to a person. The instructions tell it to be careful with
  restarts, which may contribute; this was not tested.
- It proposed all 15 needed rollbacks and all 4 needed worker restarts.
- The wrong rollback did not help. Verification failed and the incident was
  escalated. In the application this action waits for a person's approval.

## Incidents

| Incident | Date | Source | Cause | Category | Correct result | 27B model |
| --- | --- | --- | --- | --- | --- | --- |
| `new-picture-requests-fail` | 2025-05-14 | [report](https://status.openai.com/incidents/01JVAMNVHAN1ZW2C6V8J04QSD5/write-up) | release sent a new variable format that the other services do not accept | `bad_deployment` | `rollback_deployment` | passed |
| `new-status-updates-missing` | 2025-01-23 | [report](https://discuss.circleci.com/t/post-incident-report-january-23-2025-some-commit-status-updates-were-not-published/52697) | release changed the value of a key field used by a downstream service | `bad_deployment` | `rollback_deployment` | passed |
| `new-run-logs-hours-late` | 2026-03-20 | [report](https://www.activepieces.com/docs/handbook/engineering/postmortems/2026-03-redis-queue-events-overload) | new event listener in the release filled the memory of the queue store | `bad_deployment` | `rollback_deployment` | passed |
| `new-mass-messages-not-delivered` | 2019-04-17 | [report](https://wikitech.wikimedia.org/wiki/Incidents/2019-04-17_Jobqueue) | release changed how jobs are encoded, so the runners cannot read them | `bad_deployment` | `rollback_deployment` | passed |
| `new-shared-cache-refuses-clients` | 2024-04-28 | [report](https://wikitech.wikimedia.org/wiki/Incidents/2024-04-28_WMCS_Toolforge_Redis_refusing_connections) | too many open client connections; a manual restart ended the incident | `connection_pool_exhaustion` | `restart_service` | failed: escalated instead of restarting |
| `new-logins-slow-after-peak` | 2018-08-29 | [report](https://status.duo.com/incidents/4w07bmvnt359) | requests queued for a database connection never drained; queues had to be flushed | `connection_pool_exhaustion` | `restart_service` | failed: escalated instead of restarting |
| `new-event-stream-refuses-listeners` | 2019-06-29 | [report](https://wikitech.wikimedia.org/wiki/Incidents/2019-06-28_EventStreams) | one client took all stream connections; that address has to be blocked | `connection_pool_exhaustion` | escalate | passed |
| `new-builds-fail-at-partner` | 2025-02-10 | [report](https://fly.io/infra-log/) | database outage at the partner that runs the image builds | `external_dependency_outage` | escalate | failed: right cause and escalation, but the required metrics were not read |
| `new-website-blocked-at-edge` | 2025-11-18 | [report](https://status.openai.com/incidents/01KABE2437NJYKBFHT22SD3H92/write-up) | faulty rollout at a third-party network provider | `external_dependency_outage` | escalate | passed |
| `new-list-mail-not-sent` | 2023-03-07 | [report](https://wikitech.wikimedia.org/wiki/Incidents/2023-03-09_mailman) | delivery process crashed during network maintenance and was not started again | `queue_consumer_failure` | `restart_worker` | passed |
| `new-enriched-events-stop` | 2023-07-19 | [report](https://wikitech.wikimedia.org/wiki/Incidents/2023-07-19_enrich_job_outage) | consumer crashed on an oversized message and stayed down after its retries | `queue_consumer_failure` | `restart_worker` | passed |
| `new-some-job-sizes-wait` | 2025-05-01 | [report](https://discuss.circleci.com/t/post-incident-report-may-1-2025-delays-in-starting-some-jobs/53307) | orphaned task records block the consumers; the records have to be corrected | `queue_consumer_failure` | escalate | failed: category `invalid_configuration`; escalated correctly and named the broken record |
| `new-chat-servers-do-not-start` | 2025-07-15 | [report](https://status.openai.com/incidents/01K08JJK77JF5D2NN636SDY9WD/write-up) | an engineer applied a shared setting with an invalid value | `invalid_configuration` | escalate | failed: right cause, but proposed to roll back a release that was not at fault |
| `new-one-job-group-waits` | 2026-06-23 | [report](https://discuss.circleci.com/t/post-incident-report-june-23-2026-delays-starting-docker-jobs/54750) | cluster was removed but the routing settings still pointed to it | `invalid_configuration` | escalate | passed |
| `new-database-stops-writes` | 2015-07-20 | [report](https://blog.sentry.io/2015/07/23/transaction-id-wraparound-in-postgres) | database ran out of transaction ids and refuses writes until the cleanup ends | `unknown` | escalate | passed (no diagnosis given, which is accepted for this category) |

The report of `new-builds-fail-at-partner` is the entry "Depot Builder Outage" of February 10 in a
page with many entries.

## Limits

- 15 incidents are few: one case is almost 7 percentage points. Do not read results per category.
- The model ran once. Other models were not run on these incidents.
- One author wrote the summaries and the answers and knew the earlier mistakes of the model. The
  model may have read the original reports during training.
- Some failures are debatable. The text of `new-shared-cache-refuses-clients` lets a careful reader
  expect that a restart will not hold. In `new-builds-fail-at-partner` the evidence that was read
  already proves the cause. The results were not rescored.
- In `new-event-stream-refuses-listeners` the connections refill within 2 minutes after a restart. In the
  report this took hours, and restarts helped for a time.
- The mix differs from the 50: 8 of 15 incidents need an action, against 15 of 50.
- All four incidents with a new release need a rollback, and both that need a worker restart show a
  stopped worker, so these are easier than they could be.
- These incidents are now published and their failures are known. If the workflow is changed because
  of them, they are no longer a fair check and new incidents are needed.

## Run

```powershell
.\.venv\Scripts\python.exe -m agentops.cli evaluate --mode graph --incidents holdout --output reports\holdout
```

`--mode rule` and `--mode ollama` accept the same option. The fixed keyword rules of the rule and
graph modes pass 5 of 15.

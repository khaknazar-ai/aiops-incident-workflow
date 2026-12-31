# Incidents based on public outage reports

50 simulator incidents follow real outages that the affected companies described in public.
They are **based on** those reports. They are not recorded production data.

**Taken from the report:** the cause, what the engineers did, and in simplified form how the
failure developed. Some error rates also come from the report.

**Invented for the simulator:** service names, versions, log lines, settings and all other numbers.
Company names are removed so that a model cannot simply recognise a famous outage. A model may
still have read the original reports during training.

## How the answers were chosen

- The answers were written from the reports before any language model was run on these incidents.
  A separate review then compared all of them with the reports. Two incidents with a second
  defensible answer were replaced, and misleading log lines and numbers were corrected.
- `rollback_deployment` is expected only when rolling back a release fixed the incident. The
  simulator cannot revert a setting, so reverted configuration changes are escalated.
- `restart_service` and `restart_worker` stand for the closest real remedy, which reset the stuck
  part: a failover that reset a proxy's connections, a terminated server, a redeployed or reset
  consumer deployment.
- In all other cases the correct result is to escalate to a person.
- Reports with two defensible answers were left out when this was noticed, for example expired
  certificates, or a configuration mistake that was shipped inside a release.
- `unknown` means that the cause is outside the five categories. No diagnosis at all is also
  accepted there if the evidence was read and the incident was escalated, because the model is
  told to select none when none is supported.
- Any other action leaves the symptoms in place, so a wrong action cannot look like a repair.

## Limits

- 40 of 50 incidents come from one company's monthly reports, so its systems are over-represented.
- The set is not balanced: 35 of 50 answers are to escalate. An agent that always escalates
  would choose the right action in 35 cases. Read results per category, not only as one total.
- Few incidents have a restart as the answer: 2 for `restart_service` and 2 for `restart_worker`.
- The diagnosis rate in a report leaves out most cases without a diagnosis. Compare the number of correct
  diagnoses with all 50 cases instead.
- Configuration incidents are harder to diagnose here than for a person. The model reads the log
  lines and settings, but a hypothesis must link two entries of a fact list, and most settings
  and log lines are not in that list.
- One author wrote the summaries and the answers from the linked texts.
- The workflow was improved on these incidents. For a check on others see
  [the 15 incidents kept out of development](holdout-incidents.md).

| Category | Incidents |
| --- | --- |
| `bad_deployment` | 12 |
| `connection_pool_exhaustion` | 6 |
| `external_dependency_outage` | 10 |
| `queue_consumer_failure` | 3 |
| `invalid_configuration` | 12 |
| `unknown` | 7 |

## Run

```powershell
.\.venv\Scripts\python.exe -m agentops.cli evaluate --mode graph --incidents reference --output reports\reference
```

`--mode rule` and `--mode ollama` accept the same option. The rule and graph modes use fixed
keyword rules written for the five original scenarios, so they are expected to fail most of these.

## Incidents

| Incident | Date | Source | Cause | Category | Correct result |
| --- | --- | --- | --- | --- | --- |
| `ref-package-download-failures` | 2023-07-20 | [report](https://blog.rust-lang.org/inside-rust/2023/07/21/crates-io-postmortem/) | release built download URLs without a path separator | `bad_deployment` | `rollback_deployment` |
| `ref-platform-tasks-delayed` | 2022-08 | [report](https://status.heroku.com/incidents/2451) | dependency upgrade in the release caused lock waits in task workers | `bad_deployment` | `rollback_deployment` |
| `ref-migration-jobs-fail-at-start` | 2025-02-03 | [report](https://github.blog/news-insights/company-news/github-availability-report-february-2025/) | release referenced container images that were never published | `bad_deployment` | `rollback_deployment` |
| `ref-write-requests-time-out` | 2025-01-09 | [report](https://github.blog/news-insights/company-news/github-availability-report-january-2025/) | release introduced a query that saturated the primary database | `bad_deployment` | `rollback_deployment` |
| `ref-permission-checks-fail` | 2023-11-03 | [report](https://github.blog/news-insights/company-news/github-availability-report-november-2023/) | optimisation in the release leaked memory under production load | `bad_deployment` | `rollback_deployment` |
| `ref-project-pages-error` | 2022-10-13 | [report](https://github.blog/news-insights/company-news/github-availability-report-october-2022/) | release required a value but did not always set its default | `bad_deployment` | `rollback_deployment` |
| `ref-permission-queries-rejected` | 2024-03-15 | [report](https://github.blog/news-insights/company-news/github-availability-report-march-2024/) | framework upgrade generated SQL that the database proxy does not support | `bad_deployment` | `rollback_deployment` |
| `ref-settings-writes-surge` | 2026-03-03 | [report](https://github.blog/news-insights/company-news/github-availability-report-march-2026/) | bug in the release expired every cache entry at once | `bad_deployment` | `rollback_deployment` |
| `ref-review-results-missing` | 2026-09-28 | [report](https://github.blog/news-insights/company-news/github-availability-report-september-2026/) | release stopped sending the full result to some customers | `bad_deployment` | `rollback_deployment` |
| `ref-valid-keys-rejected` | 2026-07-21 | [report](https://github.blog/news-insights/company-news/github-availability-report-july-2026/) | regression in the release rejected one valid login method | `bad_deployment` | `rollback_deployment` |
| `ref-datastore-slow-under-load` | 2026-01-15 | [report](https://github.blog/news-insights/company-news/github-availability-report-january-2026/) | new major version caused resource contention under load | `bad_deployment` | `rollback_deployment` |
| `ref-jobs-not-distributed` | 2021-11-08 | [report](https://discuss.circleci.com/t/incident-report-november-8-2021-jobs-stuck-in-a-not-running-state/41890) | release wrote records the previous version cannot read; rollback was already done | `bad_deployment` | escalate |
| `ref-proxy-stuck-after-write-pause` | 2026-11-25 (15:55 UTC) | [report](https://github.blog/news-insights/company-news/github-availability-report-november-2026/) | proxy stayed overloaded with an exhausted pool after a short write pause | `connection_pool_exhaustion` | `restart_service` |
| `ref-one-host-stalls` | 2024-12 | [report](https://blog.val.town/blog/post-mortem-exhausted-host-connection-pool) | deadlocked queries without a timeout held pool slots permanently | `connection_pool_exhaustion` | `restart_service` |
| `ref-errors-during-table-change` | 2025-04-23 (07:00 UTC) | [report](https://github.blog/news-insights/company-news/github-availability-report-april-2025/) | a running schema change and query load used up the database connections | `connection_pool_exhaustion` | escalate |
| `ref-brief-recurring-timeouts` | 2023 | [report](https://incident.io/blog/database-performance) | application opens far too many short transactions; needs a code change | `connection_pool_exhaustion` | escalate |
| `ref-shared-database-busy` | 2026-10-06 | [report](https://github.blog/news-insights/company-news/github-availability-report-october-2026/) | another service used all shared database connections; that load must be stopped | `connection_pool_exhaustion` | escalate |
| `ref-workflows-not-progressing` | 2023-03-29 | [report](https://github.blog/news-insights/company-news/github-availability-report-april-2023/) | contention filled the router transaction pool; load must be throttled | `connection_pool_exhaustion` | escalate |
| `ref-key-value-reads-fail` | 2025-06-12 | [report](https://blog.cloudflare.com/cloudflare-service-outage-june-12-2025/) | third-party storage provider outage | `external_dependency_outage` | escalate |
| `ref-alerts-delivered-late` | 2025-10-20 | [report](https://incident.io/blog/service-disruption-october-20th-2025) | telecom provider outage; retries slow the workers down | `external_dependency_outage` | escalate |
| `ref-workspaces-fail-in-editor` | 2026-04-16 | [report](https://github.blog/news-insights/company-news/github-availability-report-april-2026/) | upstream download service failed | `external_dependency_outage` | escalate |
| `ref-one-model-fails` | 2026-08-27 | [report](https://github.blog/news-insights/company-news/github-availability-report-august-2026/) | model provider degradation | `external_dependency_outage` | escalate |
| `ref-search-tool-errors` | 2026-07-16 | [report](https://github.blog/news-insights/company-news/github-availability-report-july-2026/) | web search provider degradation | `external_dependency_outage` | escalate |
| `ref-hosted-builds-wait` | 2021-03-15 | [report](https://github.blog/news-insights/company-news/github-availability-report-march-2021/) | authentication provider outage | `external_dependency_outage` | escalate |
| `ref-chat-notifications-missing` | 2026-03-24 | [report](https://github.blog/news-insights/company-news/github-availability-report-march-2026/) | outage of an upstream dependency of the chat integration | `external_dependency_outage` | escalate |
| `ref-workspace-image-builds-fail` | 2025-10-20 | [report](https://github.blog/news-insights/company-news/github-availability-report-october-2025/) | third-party image registry outage | `external_dependency_outage` | escalate |
| `ref-packages-unavailable` | 2022-11-25 | [report](https://github.blog/news-insights/company-news/github-availability-report-december-2022/) | managed database provider had a regional outage | `external_dependency_outage` | escalate |
| `ref-marketing-pages-down` | 2024-12-20 | [report](https://github.blog/news-insights/company-news/github-availability-report-december-2024/) | third-party content provider outage | `external_dependency_outage` | escalate |
| `ref-container-jobs-not-starting` | 2021-05-21 | [report](https://discuss.circleci.com/t/postmortem-may-21-2021-delay-in-starting-docker-jobs-machine-remote-docker-environments-blocked/40274) | consumers lost their channels after an acknowledgement timeout | `queue_consumer_failure` | `restart_worker` |
| `ref-background-jobs-late` | 2023-08-29 | [report](https://github.blog/news-insights/company-news/github-availability-report-august-2023/) | consumer group was stuck in a rebalancing loop | `queue_consumer_failure` | `restart_worker` |
| `ref-event-deliveries-stuck` | 2022-10-05 | [report](https://github.blog/news-insights/company-news/github-availability-report-october-2022/) | workers are blocked by endless retries; the source has to be stopped | `queue_consumer_failure` | escalate |
| `ref-object-writes-rejected` | 2025-03-21 | [report](https://blog.cloudflare.com/cloudflare-incident-march-21-2025/) | rotated credential was set in the wrong environment and the old one was deleted | `invalid_configuration` | escalate |
| `ref-read-endpoint-empty` | 2024-08-14 | [report](https://github.blog/news-insights/company-news/github-availability-report-august-2024/) | database settings change broke health check replies | `invalid_configuration` | escalate |
| `ref-container-registry-errors` | 2023-01-30 (21:31 UTC) | [report](https://github.blog/news-insights/company-news/github-availability-report-february-2023/) | cache started to require a password that the fixed connection string lacks | `invalid_configuration` | escalate |
| `ref-archive-downloads-fail` | 2026-02-12 (10:38 UTC) | [report](https://github.blog/news-insights/company-news/github-availability-report-february-2026/) | wrong network setting made a healthy internal service look unreachable | `invalid_configuration` | escalate |
| `ref-repository-operations-down` | 2025-01-13 | [report](https://github.blog/news-insights/company-news/github-availability-report-january-2025/) | traffic routing change made the load balancer drop internal requests | `invalid_configuration` | escalate |
| `ref-integration-events-delayed` | 2024-07-05 | [report](https://github.blog/news-insights/company-news/github-availability-report-july-2024/) | configuration change removed authentication from job requests | `invalid_configuration` | escalate |
| `ref-timeline-entries-missing` | 2024-06-05 | [report](https://github.blog/news-insights/company-news/github-availability-report-june-2024/) | after a secret rotation one service was still configured with the old secret | `invalid_configuration` | escalate |
| `ref-model-list-shrinks` | 2026-06-17 | [report](https://github.blog/news-insights/company-news/github-availability-report-june-2026/) | catalog configuration change contained values the service rejects | `invalid_configuration` | escalate |
| `ref-new-records-not-saved` | 2022-03-29 | [report](https://github.blog/news-insights/company-news/github-availability-report-march-2022/) | new database cluster was set up without the insert permission | `invalid_configuration` | escalate |
| `ref-runs-start-late` | 2026-03-05 | [report](https://github.blog/news-insights/company-news/github-availability-report-march-2026/) | wrong cache balancer settings sent traffic to the wrong host | `invalid_configuration` | escalate |
| `ref-source-imports-fail` | 2025-04-23 (19:13 UTC) | [report](https://github.blog/news-insights/company-news/github-availability-report-april-2025/) | configuration change removed the access of the import workers | `invalid_configuration` | escalate |
| `ref-emails-not-sent` | 2023-12-28 | [report](https://github.blog/news-insights/company-news/github-availability-report-december-2023/) | some mail servers were not updated with the rotated credentials | `invalid_configuration` | escalate |
| `ref-new-authorizations-fail` | 2023-06-08 | [report](https://status.heroku.com/incidents/2558) | a 32-bit foreign key column overflowed | `unknown` | escalate |
| `ref-build-machines-lose-calls` | 2025-12-18 (16:33 UTC) | [report](https://github.blog/news-insights/company-news/github-availability-report-december-2025/) | packet loss on the network path between one region and one edge site | `unknown` | escalate |
| `ref-rate-limit-store-lost` | 2025-01-30 | [report](https://github.blog/news-insights/company-news/github-availability-report-january-2025/) | hardware failure of the host that runs the rate limit cache | `unknown` | escalate |
| `ref-capacity-lost-in-one-site` | 2023-07-21 | [report](https://github.blog/news-insights/company-news/github-availability-report-july-2023/) | partial power loss in a data center | `unknown` | escalate |
| `ref-webhook-delay-grows` | 2023-08-15 | [report](https://github.blog/news-insights/company-news/github-availability-report-august-2023/) | sustained load spike above capacity; workers are healthy | `unknown` | escalate |
| `ref-signed-out-pages-time-out` | 2026-06-08 | [report](https://github.blog/news-insights/company-news/github-availability-report-june-2026/) | abusive automated traffic overloaded the servers for signed-out visitors | `unknown` | escalate |
| `ref-notifications-slow-at-peak` | 2025-02-25 | [report](https://github.blog/news-insights/company-news/github-availability-report-february-2025/) | worker pool is too small for the daily peak; it has to be scaled out | `unknown` | escalate |

# Uploaded documents

A caller can upload a manuscript, list and read its metadata, and delete it. The feature is off by default. No `/api/v1/documents` route returns document text: the text is stored encrypted and read back by server-side jobs such as [critique](#critique), or as redacted, 4,096-character-capped located spans through `GET /api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt` for callers in the run's organization once the owner attaches the document to a run.

## Routes

Mounted at `/api/v1/documents` in `src/api/main.py` (`src/api/routes/documents.py`). Every route requires authentication. Every query filters on the caller's organization and user id, so another caller's document is a 404, never a 403.

| Method and path | Purpose | Success | Errors |
|---|---|---|---|
| `POST /api/v1/documents` | upload one file (`multipart/form-data`, field `file`, optional `declared_authors` as a JSON list of at most 20 names of at most 100 characters) | 201, `DocumentOut` | 404 when uploads are off; 411 without `Content-Length`; 413 over the size limit; 415 for an unsupported or mismatched type; 400 `invalid_multipart` (or the multipart parser's own status) for a body that is not valid multipart; 422 for a missing file, bad authors, or an extraction refusal (`too_many_pages`, `too_much_text`, `encrypted_pdf`, `no_text`, `malformed_pdf`, `extraction_timeout`, `output_too_large`, `extraction_resource_limit`, `extraction_cpu_limit`, `no_tabular_data`, `malformed_csv`, `too_many_columns`, `too_many_rows`, `cell_too_long`); 429 `upload_quota_exceeded`; 503 `retention_unavailable`, `document_storage_unavailable` or `extraction_busy` |
| `GET /api/v1/documents` | the caller's newest documents (`limit` 1 to 50) | 200, a list of `DocumentOut` | 404 when uploads are off; 503 `document_storage_unavailable` |
| `GET /api/v1/documents/{document_id}` | one document's metadata | 200, `DocumentOut` | 404; 503 `document_storage_unavailable` |
| `POST /api/v1/documents/{document_id}/evidence` | attach an owner's live document as zero-copy run evidence (`run_id`, optional `task_id`, optional canonical `locator` defaulting to `char:0-<char_count>`) | 201 (`AttachDocumentEvidenceOut`), or 200 on idempotent replay | 404 when uploads are off or document/run/task is missing or foreign; 409 `run_not_accepting_evidence` for terminal/cancelling runs; 422 `invalid_locator` or `unresolvable_locator`; 503 `retention_unavailable` or `document_storage_unavailable` |
| `POST /api/v1/documents/{document_id}/correlations` | extract typed numeric series from an uploaded CSV or PDF table and compute pairwise correlation (Spearman default, optional Pearson, at most 25 columns per request, `n >= 10`, Holm-Bonferroni correction, confidence interval, and `association, not causation` disclaimer) | 200, `TabularCorrelationOut` | 404 when uploads are off or the document is not owned/found; 422 (`unsupported_tabular_media_type`, `no_tabular_data`, `malformed_csv`, `too_many_rows`, `too_many_columns`, `cell_too_long`, `invalid_columns`, `insufficient_numeric_columns`, `insufficient_sample_size`, `constant_series`, `correlation_failed`); 503 `document_storage_unavailable` |
| `DELETE /api/v1/documents/{document_id}` | delete the document and invalidate linked upload-evidence snapshot artifacts | 204 | 404 |

`DocumentOut` carries `id`, `filename`, `media_type`, `char_count`, `page_count`, `text_sha256` (the SHA-256 of the extracted text as UTF-8), `invisible_chars_removed` and `expires_at`. `DELETE` works whether or not uploads are enabled, so data stored earlier can always be removed.

## Upload evidence retention (zero-copy encrypted reference)

Attaching an uploaded document as run evidence (`POST /api/v1/documents/{document_id}/evidence`) writes no plaintext copy to `SOURCE_SNAPSHOT_DIR` and stores no document text, filename, or declared authors in `agent_artifacts` or `agent_evidence`. Instead, `agent_artifacts` stores an opaque reference (`storage_uri = "uploaded-document://<document_id>"`) with structural metadata only, and `agent_evidence` stores the SHA-256 digest (`text_sha256`), pre-verified canonical locator, and `trust = "user_supplied"`.

Deleting a document, letting it expire (`expires_at <= now()`), or erasing the user under GDPR removes the sole ciphertext copy in `uploaded_documents`, transitions linked `agent_artifacts` rows to `status = "invalidated"` (`metadata.invalidation_reason = "source_purged"`), and reduces each linked `agent_evidence` row's `locator` to its canonical numeric span (`<locator_scheme>:<locator_start>-<locator_end>`). On the retention path, linked evidence locators are reduced and committed before the upload is purged, and only documents whose organization's clear step succeeded are purged in that sweep; an upload whose clear step fails is kept and retried on the next sweep. `agent_evidence` and `agent_claim_supports` rows remain intact otherwise (earlier stored reports keep their copied locator text); `GET /api/v1/runs/{run_id}/evidence` reports `source_status = "source_purged"` fail-closed (even before the background sweep runs), `GET /api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt` returns `availability = "unavailable"` and `excerpt = null`, and `SourceAcquisitionService.read_excerpt` raises `SourcePurgedError`.

Accepted types are `application/pdf`, `text/markdown`, `text/plain`, and `text/csv` (`application/csv`). The declared type must agree with the content: a PDF declared as text or CSV, or text declared as PDF, is a 415. The request body is cut off at `DOCUMENT_MAX_BYTES` plus 64 KiB whatever the headers claim. A PDF is extracted in a child process with its own deadline (`DOCUMENT_EXTRACT_TIMEOUT_S`), which also covers the wait for an extraction slot; plain text, Markdown, and CSV uploads are decoded and validated in a thread, not a child process. CSV uploads and structured tables extracted from PDF text are parsed into bounded, row-aligned numeric series with per-column exclusion diagnostics (`src/core/acquisition/tabular.py`).

## Settings

| Setting | Default | Effect |
|---|---|---|
| `DOCUMENT_UPLOADS_ENABLED` | `false` | Serves the `POST` upload, `POST` evidence, `POST` correlations, and two `GET` routes; off, they answer 404 |
| `DOCUMENT_ENCRYPTION_KEY` | empty | Fernet key (a comma-separated list rotates: the first encrypts, all decrypt). Startup fails when a document feature is on and the key is blank or invalid |
| `DOCUMENT_MAX_BYTES` | 20 MiB | Largest accepted upload |
| `DOCUMENT_MAX_PAGES` | 300 | Largest PDF page count |
| `DOCUMENT_MAX_CHARS` | 2,000,000 | Largest extracted text |
| `DOCUMENT_EXTRACT_TIMEOUT_S` | 60 | Deadline for one extraction |
| `DOCUMENT_RETENTION_DAYS` | 30 | Days until `expires_at` |
| `DOCUMENT_UPLOADS_PER_DAY` | 20 | Uploads per user per day; a failed extraction still counts |
| `DOCUMENT_PURGE_INTERVAL_S` | 3600 | Seconds between sweeps that delete expired documents |
| `DOCUMENT_CRITIQUE_ENABLED` | `false` | Serves the critique routes (see below) |
| `DOCUMENT_REVISION_ENABLED` | `false` | Serves the revision routes (see below) |
| `PROVIDER_TERMS_VERIFIED_ON` | empty | ISO date the model provider's terms were checked; critique and revision start only when it is not in the future |

## Storage, retention and deletion fence

The extracted text, the filename and the declared authors are stored encrypted; the original bytes are never stored. Expired documents are deleted by a sweep that runs in every worker at start and then every `DOCUMENT_PURGE_INTERVAL_S`. An upload is refused with 503 `retention_unavailable` while that sweep is not running (no database, or the loop has stopped), so nothing is stored that nothing will expire. Erasing a user (`DELETE /api/v1/users/{user_id}/gdpr`) deletes their documents.

Every document row carries a monotonically increasing `deletion_generation`, captured as `captured_deletion_generation` on each critique, similarity-check and revision job at admission. User deletion (`DELETE /api/v1/documents/{document_id}`), retention purge (`purge_expired`) and GDPR erasure (`DELETE /api/v1/users/{user_id}/gdpr`) all serialize on the parent `uploaded_documents` row(s) with `SELECT ... FOR UPDATE` in deterministic ascending `(document_id, job_id)` order, increment `deletion_generation`, and remove owned derived records and parent rows in the same transaction before releasing the lock. Job result writers never hold a database lock across a model or network call: they check the fence before provider calls, and at commit time lock the parent document row(s) (including governed comparison documents) and the job row in the same `(document_id, job_id)` order, verify parent existence, ownership, unexpired status and matching `deletion_generation`, persist derived rows, and transition the job to terminal status in one transaction.

**Passage library rows for uploads.** `library_passages` rows derived from an uploaded document hold only a `char` locator, content and passage digests, and a 384-dimensional embedding vector (never text and never the filename), linked by `document_id REFERENCES uploaded_documents(id) ON DELETE CASCADE`. They are derived records removed in the same transaction as the upload on every deletion path: `_delete_derived_records` deletes them explicitly on user deletion and GDPR erasure (and cancels any in-process `library-ingest:<document_id>` task), while the PostgreSQL retention purge removes them via the cascading foreign key without granting `cerebro_maint` any direct table privilege. Upload passage ingestion (`src/core/library/ingestion.py::ingest_document`) checks expiry before decrypting, embeds locally off the transaction, and commits under a `FOR UPDATE` lock on `uploaded_documents` after re-checking existence and expiry so a late write stores nothing. Stored vectors are derived from plaintext and are not encrypted while the upload exists (and backups taken in that window include them); after deletion the live table holds none. A research run whose workflow allowlists `library.search` and whose requester UUID matches `uploaded_documents.user_id` in the same organization may read unexpired upload passages through `library.search` (unless content tracing is enabled or no document cipher is configured). Immediately before model dispatch, `live_document_ids` re-checks every shown upload and drops deleted or expired entries; a delete that lands after that re-check and before the provider receives the request is not caught. After an upload is deleted, what is gone is the document row and ciphertext, its `library_passages` rows, readable evidence (`read_excerpt` raises `SourcePurgedError` and the excerpt route returns `unavailable`), and any verbatim run of 8 or more words matching a shown upload passage (withheld on worker exit before logging, caching, or returning); what may remain is a paraphrase or a quote under 8 words written by a model in run results and reports, and whatever the run's model provider received.

## Critique

A critique sends the document text to a third-party model, so it also needs `PROVIDER_TERMS_VERIFIED_ON`, `GEMINI_API_KEY`, and a request that acknowledges the consent text for the configured model and host. Each retained finding quotes a located span of the document.

A critique request may optionally name a completed (`succeeded` or `partial`) `similarity_check_id` owned by the same user in the same organization for the same document whose recorded `document_text_sha256` matches the document's `text_sha256`. A foreign or other-document check returns 404; an incomplete check returns 409 `similarity_check_not_complete`; a missing or mismatched document digest returns 409 `document_digest_mismatch`. Requests with a similarity check must echo the `critique-consent-v2` consent variant (requests without one must echo `critique-consent-v1`). Only the `citations` reviewer receives the bounded, delimited untrusted text-reuse block (up to 30 non-`quoted_and_cited` matches, with third-party titles capped and sanitized, own/comparison uploads labelled `own upload #n`, and no source excerpts or URLs). The plain-text report states the attached check's id, completion date, searched-source counts, partial reasons if partial, or whether an attached check was since deleted or could not be read.

Routes in `src/api/routes/critiques.py`, all under authentication and owner scope; all but the first answer 404 while `DOCUMENT_CRITIQUE_ENABLED` is false:

| Route | Purpose |
|---|---|
| `GET /api/v1/critique-config` | enablement, model, hosts, limits and consent texts (`critique-consent-v1` and `critique-consent-v2`) |
| `POST /api/v1/documents/{document_id}/critiques` | start a critique (202), optionally attaching `similarity_check_id` |
| `GET /api/v1/documents/{document_id}/critiques` | list a document's critiques |
| `GET /api/v1/critiques/{critique_id}` | status and findings |
| `GET /api/v1/critiques/{critique_id}/report` | plain-text report |
| `DELETE /api/v1/critiques/{critique_id}` | delete and stop the run |

## Revision

A revision pass proposes bounded sentence-window edits grounded in a completed (`succeeded` or `partial`) critique's findings, subject to deterministic anti-fabrication guards (citations, numbers, ranges, units, named sources, polarity/certainty, preservation, scripts, markup, delimiter echo, overlaps) and bounded verifier rounds. Unsupported citations, numbers or results become author flags rather than inserted prose; attached similarity matches remain flags and block edits over unattributed spans. Revised and tracked outputs are rebuilt on read from the document text and accepted items; text outside accepted spans stays byte-equivalent under the declared normalization contract.

Routes in `src/api/routes/revisions.py`, all under authentication, `SessionDep` and owner scope; all answer 404 while `DOCUMENT_REVISION_ENABLED` is false:

| Route | Purpose |
|---|---|
| `POST /api/v1/critiques/{critique_id}/revisions` | start a revision pass (202), echoing `revision-consent-v1` and optionally attaching `similarity_check_id` |
| `GET /api/v1/critiques/{critique_id}/revisions` | list a critique's revision passes (`limit` 1 to 20) |
| `GET /api/v1/revisions/{revision_id}` | status, counts and per-finding/match items |
| `GET /api/v1/revisions/{revision_id}/tracked` | plain-text tracked-changes download (409 while active or failed) |
| `GET /api/v1/revisions/{revision_id}/revised` | plain-text revised download (409 while active, failed, or with no accepted edits) |
| `DELETE /api/v1/revisions/{revision_id}` | delete and stop the run |

## Model-call budget and accounting

Critique and revision calls count against the organization's daily dollar limit (`COST_DAILY_BUDGET_LIMIT`) in `model_call_reservations` as well as the character quotas in `usage_ledger`. `build_review_model` bounds each provider request with `max_output_tokens=CRITIQUE_MAX_OUTPUT_TOKENS` (`32,768`), and `GeminiReviewModel` rejects chat clients without a positive `max_output_tokens` and refuses to send unless a governor is bound; after inserting the job row, the critique and revision routes bind the model(s) to a `DocumentJobJournalOwner` (`owner_kind="document_job"`, `owner_id` `critique:<id>` or `revision:<id>`) that re-checks the deletion fence after the rate-limiter wait and routes each send through `invoke_model`. Input tokens are reserved at the prompt's UTF-8 byte length, output tokens at the effective output cap (the smaller of the request's `max_output_tokens` and the model's published output limit from `DOCUMENT_MODEL_PRICING`, or the published limit when no request cap is supplied), and unpriced model ids are refused before any send. In a revision pass, generation (including parse retries) and verification share one journal and governor.

A refused call (daily spend cap, job ceiling, earlier unknown spend, lost owner, or unpriced model) stops before any provider send. In a critique, the affected role fails with the refusal exception's type name in `role_outcomes[role]["error_type"]`, ending the job as `partial` if other roles succeeded or `failed` (`all_roles_failed`) if every role failed. In a revision, the refusal is logged on `revision_call_failed` with its `error_type` and flags the finding as `generation_failed`, ending the job as `partial` if another finding produced a non-`generation_failed` outcome or `failed` (`generation_failed_all`) if every attempted finding failed. Job-level `status_reason` does not say which limit refused the call; the role's `error_type` and the `revision_call_failed` log do.

The runner that starts a job reconciles any open reservations for that job on exit (a runner whose start CAS returns false does not reconcile, and a deleted job row is ignored). A job whose process crashes keeps its open reservations in `model_call_reservations`, where they count conservatively at their reserved upper bound toward `COST_DAILY_BUDGET_LIMIT` for the rest of that UTC day.

## End-to-end stack

`docker-compose.e2e.yml` extends `docker-compose.yml` for the journey suite only: it turns uploads and critique on with a throwaway key and serves `tests/e2e/stack_app.py`, which replaces the review model with a fixture, so no journey calls a provider. The base compose file and production keep every document feature off.

## Source map

- `src/api/routes/documents.py`: document upload/list/read/delete/evidence routes
- `src/api/routes/critiques.py`: critique routes
- `src/api/routes/similarity_checks.py`: similarity-check routes
- `src/api/routes/revisions.py`: revision routes
- `src/services/document_evidence_service.py`: zero-copy attachment of uploaded documents as run evidence
- `src/services/document_ingestion.py`: type sniffing, extraction, `require_document_key`, `run_purge_loop`
- `src/services/document_fence.py`: deletion-fence locking, verification, `FencedReviewModel`, and fenced deletion
- `src/services/document_jobs.py`: quota admission, CAS status transitions, deadlines and fenced commits
- `src/services/revision/`: windowing, anti-fabrication guards, verifier gate, apply and tracked/revised rendering
- `src/services/revision_service.py`: revision consent, budget reservation and runner
- `src/repositories/document_job_journal.py`: `DocumentJobJournalOwner` (`document_job` journal owner for critique and revision jobs)
- `src/repositories/uploaded_document_repository.py`: owner-scoped storage, quota ledger, fenced delete and purge
- `src/repositories/revision_repository.py`: owner-scoped revision and item persistence
- `src/models/db/uploaded_document.py`, `document_critique.py`, `similarity_check.py`, `document_revision.py`: ORM tables
- `src/core/acquisition/extract_child.py`: the extraction child process
- `src/core/acquisition/tabular.py`: bounded CSV and PDF-table extraction into typed numeric series with exclusion diagnostics
- `src/core/memory_encryption.py`: `document_cipher`

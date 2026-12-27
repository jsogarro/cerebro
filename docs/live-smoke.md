# Live Gemini smoke

This smoke checks a research run and a manuscript critique through the production
Gemini clients. A paid run is blocked pending confirmation that the Gemini API's
`generateContent.maxOutputTokens` includes thinking tokens for the served model.
The offline recording transport verifies the route and request body. Only a paid
run can establish provider behaviour.

## What it proves

- A launched research run on the default workflow succeeds against the real
  provider, stores evidence whose excerpts read back as available, and keeps a
  `research_report` artifact whose stored bytes match their digest.
- A run-bound report is generated, every minted citation verifies through the
  evidence excerpt route, and the result is recorded as `citation_verified`
  (`true`, or `none_minted` when the model produced no citation).
- A critique of a short manuscript finishes `succeeded`, with every finding's
  quote equal to the document text at its offsets, and at least one finding.
- Every provider call is in the model-call journal: the critique's calls number
  at least five, and no call of either path is unknown or still open.

## Spend control

The product's model-call journal is the spend authority. Every call is reserved
before dispatch against the owner's token and dollar ceilings and the
organization's daily cap. `docker-compose.live.yml` sets
`COST_DAILY_BUDGET_LIMIT` to `LIVE_SMOKE_MAX_USD`, so that cap, at most `$0.25`,
is the reservation ceiling. It bounds actual spend only if the published rates
and output-token bound cover every billable token. `GET /api/v1/costs` reports
journaled spend for research and critique.

A critique reserves its 32,768-token output bound (about `$0.082`) before each
call, so the cap has to cover one reservation on top of what the earlier calls
actually spent. The default cap is `$0.05`, so a critique reservation can be
refused even when the journaled cost is still below the cap.

The cap applies per UTC day. The runner refuses a paid start within the run's
15-minute limit of UTC midnight, and it stops the stack as soon as the live
test returns, which ends any critique still running. With `--keep-stack`, or
when teardown fails, background calls can continue into the next UTC day and
reserve against that day's cap, so the most a run can spend is twice the cap.

## Served model

Both product chats are built for `gemini-2.5-flash` on the Gemini API. The
locked `langchain-google-genai` maps that ID to `gemini-3.5-flash-lite` in
`_serving_model`. The wire URL still names `gemini-2.5-flash`. Standard rates
for the serving model are `$0.30` per 1M input tokens and `$2.50` per
1M output tokens, the rates in `MODEL_PRICING`. The live app records the serving
model, refuses to import if either chat would use the Interactions API, and the
receipts carry both model names.

## Running it

The zero-cap preflight accepts a placeholder key. It tears down the stack before
model listing or research starts.

```bash
LIVE_SMOKE_DRY_BOOT=1 GEMINI_API_KEY=dry-boot scripts/run_live_smoke.sh --yes-spend
```

Once the output-token bound has been verified, the paid command is
`scripts/run_live_smoke.sh --yes-spend`. It accepts `--max-usd` up to `0.25`
and `--keep-stack`. The critique requires the provider terms verification date
in `PROVIDER_TERMS_VERIFIED_ON`. The runner checks the product’s critique
configuration during preflight. It uses `docker-gate` and accepts a standalone
Compose executable through `E2E_COMPOSE`.

The key comes from `GEMINI_API_KEY`, else the repository `.env`, else `~/.env`,
read by name; it is never sourced, echoed or placed on a command line. Before
the paid stack starts, the script:

1. refuses under `CI` or `GITHUB_ACTIONS`, without `--yes-spend`, with a cap
   above `0.25`, or without a key;
2. validates the compose files with `docker compose config --quiet`;
3. boots the stack with a zero cap and checks `/ready` and
   `/__live__/limits` for disabled grammar, the zero cap and the generateContent
   route, then checks that a new account has no journal entries;
4. lists the provider's models and requires `gemini-2.5-flash`.

The key and the per-run control token are written to `staging/needles/` before
any container starts, so the bundle's secret scan covers both.

`tests/e2e/live_stack_app.py` refuses to start unless the acknowledgement is
set, the cap is at most `0.25` and equals the daily cap, the research provider
is `gemini`, and neither chat routes to the Interactions API.
`tests/e2e/live/test_live_smoke.py` carries the `live_eval` marker and repeats
the entry checks against `/__live__/limits` before its first request.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The smoke passed and the bundle verdict is `pass`. |
| 1 | The smoke failed. |
| 2 | Refused before any paid call. |
| 3 | A daily-cap refusal, or incomplete accounting in the spend receipt. |
| 4 | A secret was found in the bundle; only the diagnostic is published. |

## Output

`proof-artifacts/<time>-<sha>-live/publish/bundle/` holds `SUMMARY.md`, the
manifest, the `live_research`, `live_critique` and `live_spend` receipts, the
rendered report, the persisted outputs and the sink's spans. It holds outputs as
persisted, not raw provider HTTP bodies.

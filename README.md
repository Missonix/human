# human

**English** | [简体中文](README.zh-CN.md)

A human-like life simulation and conversational agent runtime with a three-layer multi-character persona foundation, continuous world simulation, durable PostgreSQL + pgvector long-term memory, dynamic social relationships and 3D mood pacing, full-path privacy isolation, and deterministic simulation-clock testing.

- **Current Release**: `v0.4.0` (Milestones M0–M5 completed)
- **Previous Releases**: `v0.3.0` (M4 long-term memory & privacy isolation) · `v0.2.0` (M3 living world & multi-character persona base) · `v0.1.0` (M0–M2 foundation, LLM routing, private chat, promises, and group-chat verification)

## Highlights (`v0.4.0`)

- **Dynamic social relationships, romantic exclusivity, offense checks & 3D mood pacing (M5)**:
  - Single schema migration (`0008_social.sql`) uniting user & NPC relationship cards (`[social]` config), 9-stage hysteresis state machine, unified 16-kind signal vocabulary, diminishing returns on flattery, relative betrayal trust-ceiling recovery (≤50% in 30 days), habit-based incremental neglect with non-retroactive busy excuses, and auditable causal traces (`humanctl relationship show/explain/cancel-unfriend`)
  - Hard romantic exclusivity enforced atomically in PostgreSQL (`relationships_one_romantic_partner`) and across three send-blocking gates (`process_thought_done`, `begin_send`, and `CliSim.send()` TOCTOU check) with bounded rethinking (≤2 retries)
  - Per-message preemptive `offense_check` scheduling (rule screening + `[routes.offense_check]` contextual disambiguation + deterministic fallback), banter zero-penalty exemption, receipt-bound dissatisfaction warnings, full-path `blocked` sealing (preserving in-flight `reconcile`), and cancellable delayed unfriending
  - 3D mood (`valence`, `calmness`, `energy`) rebounding from body state, world events, relationship signals, and daylight; drives reply tone, phone-glance interval, and actual split-message count budgeting (protecting all bound M2/M4/warning parts), plus audience-safe proactive impulses with atomic first-send daily quota claims
- **Long-term memory, local `bge-m3` ONNX retrieval & dynamic evolution (M4)**:
  - Single schema migration (`0007_memory.sql`) for pgvector 1024-dim episodes, append-only bitemporal facts, self notes, scoped person profiles & dual impressions, staged disclosure guards (`disclosures.yaml`), and controlled slang/contact evolution (`[memory_evolution]`)
  - Hybrid recall combining local quantized `Xenova/bge-m3` ONNX embeddings (optional `[embed]` extra via `fastembed`, pinned SHA-256 + immutable per-DB fingerprint), `rjieba` Chinese tokenization, person/time cues, multi-message batch query fusion, and UTF-8 byte-bounded context assembly
  - Independent `memory_jobs` state machine (chat-priority Digest, bedtime Consolidate, async vector backfill) decoupled from `world_progress_at`, with idempotent forgetting/deepening and full Beijing-time (`+08:00`) alignment
  - Full-path privacy isolation across private chats and minimal simulated groups (exact audience snapshots, zero-gap `CliSim.send()` delivery check, scoped schedule-block redaction) plus 9-state `promise` / `care` commitment lifecycle and cross-session blank-fact consistency guard
- **Three-layer multi-character persona base & continuous world simulation (M3)**:
  1. Universal human-like chat baseline (`src/human/characters/_base/chat_manner.yaml`)
  2. Packable per-character YAML bundles (`src/human/characters/jiang-haiyi/`, loaded via `importlib.resources`)
  3. Parameterized private & group chat prompt engines with byte-locked static prefixes for cache reuse
  - Physical body model (fatigue/sleep debt, hunger, cold, period, illness), wake-day schedules (`[start_at, end_at)`), director event pacing & cooldowns, 5 storylines, NPCs, Open-Meteo weather, RSSHub feeds (offline-guarded in `SIM`), lock-free concurrent block elaboration, reconciliation backoff, crash recovery, dated provisioning (`--as-of`), `humanctl world init`, `humanctl memory init`, and `humanctl timeline`

## Local Setup

Prepare `uv`-managed CPython 3.12, Docker, and the local `pgvector/pgvector:0.8.2-pg16` image. Configure passwords in `.env` following `.env.example` (PostgreSQL admin, sandbox, and rehearsal accounts). Calling live models also requires `OPENDESIGN_API_KEY`.

```sh
make install
# Optional: install local ONNX bge-m3 embedding support
uv sync --extra embed
make db-up
uv run humanctl db create --config config/sandbox.toml
uv run humanctl status
```

Use `make db-down` to stop PostgreSQL while preserving data volumes. Select an environment via `--config` or `HUMAN_CONFIG` (defaults to sandbox).

### Dated Provisioning, Upgrade & Timeline

```sh
# Create a sandbox database fast-forwarded to a specific Beijing date/time
uv run humanctl db create --config config/sandbox.toml --as-of 2026-12-13

# Upgrade an existing database and idempotently seed world & memory tables
uv run humanctl db migrate --config config/sandbox.toml
uv run humanctl world init --config config/sandbox.toml
uv run humanctl memory init --config config/sandbox.toml

# Inspect persisted world timeline (read-only DB mode; errors on DB failure)
uv run humanctl timeline --config config/sandbox.toml --date 2026-12-13

# Inspect relationship card, causal trace, or cancel a pending delayed unfriend
uv run humanctl relationship show 小周 --config config/sandbox.toml
uv run humanctl relationship explain 小周 --config config/sandbox.toml
uv run humanctl relationship cancel-unfriend 小周 --config config/sandbox.toml

# Offline fast-forward preview without touching any database
uv run humanctl timeline --preview --date 2027-02-21 --character jiang-haiyi --seed 42
```

## Testing & Quality

- `make test-fast` runs unit tests (seconds).
- `make test` runs unit, database, and scenario tests against real PostgreSQL (requires `make db-up`). Database tests create isolated `human_test_` databases and roles; `make test-db-clean` removes leftovers from interrupted runs.
- `make lint` runs `ruff check`, `ruff format --check`, and `mypy src/human` (strict). `make fmt` formats code.
- `make test-live` calls OpenDesign (incurs API cost) and records cassettes in `tests/cassettes/live_smoke.json` for offline unit replay.

## LLM Routing

`config/llm.toml` configures routes, fallbacks, pricing, budgets, and circuit breakers. An environment config's `llm_config` can point to an alternate file in the same directory. Application code invokes models through `human.llm.service.LLM`.

```sh
uv run humanctl db migrate --config config/rehearsal.toml
uv run humanctl --config config/rehearsal.toml llm ping --route chat --model deepseek-v4.1-flash
uv run humanctl --config config/rehearsal.toml llm purge
```

`ping` sends a single request. `bench` uses `--prefix-file` and `--prefix-chars` to test shared prompt prefixes (up to 100 requests, concurrency up to 3, requires `--allow-spend`). Both require a real clock. `purge` removes expired request/response payloads while keeping the usage ledger.

## Private Chat & Rehearsal

Sandbox uses a fake model with `60x` simulated time by default. Newly created databases start in `paused` mode; enter `/mode normal` inside the terminal chat to begin.

```sh
uv run humanctl chat --config config/sandbox.toml --as 小周
```

In sandbox mode, `/time +30m`, `/time +3h`, `/time +2d`, and `/time 2026-11-30 20:00` fast-forward the simulated clock. Exit with `/quit` or EOF. `humanctl run --config config/rehearsal.toml` runs with a real clock and live models. Switch modes externally with `humanctl mode normal|paused`.

### Private Blind Evaluation

`humanctl blind` evaluates 2–26 candidate models in rehearsal mode, writing outputs under `var/` (requires `--allow-spend`). Omit `--scripts` to run all scripts.

```sh
uv run humanctl blind --config config/rehearsal.toml \
  --models deepseek-v4-pro,kimi-k2.7-code,mimo-v2.6-flash,hy4-flash,deepseek-v4.1-flash,hy4 \
  --scripts 05-online-order,08-group-slides \
  --out var/blind/example --allow-spend
```

`humanctl blind-interactive` runs dynamic two-way blind evaluation with a fixed peer model (`--peer-model`, default `deepseek-v4-pro`). `--out` must be a direct subdirectory under `var/blind/`.

```sh
uv run humanctl blind-interactive --config config/rehearsal.toml \
  --models deepseek-v4-pro,kimi-k2.7-code,mimo-v2.6-flash,hy4-flash,deepseek-v4.1-flash,hy4 \
  --scripts i01-crush-distant,i04-lover-quarrel \
  --out var/blind/interactive-example --allow-spend
```

Share `review.html` or `review.md` with reviewers (`answers.json` maps anonymous versions; `statistics.json` tracks candidate and peer usage).

### Group-Chat Blind Evaluation

`humanctl blind-group` runs multi-day group-chat scripts (`g01`, `g02`) in rehearsal mode with fixed role-playing group members.

```sh
uv run humanctl blind-group --config config/rehearsal.toml \
  --models deepseek-v4-pro,mimo-v2.6-flash,kimi-k2.7-code \
  --member-model deepseek-v4-pro --seed 42 --concurrency 2 \
  --out var/blind/group-example --allow-spend
```

## Directory Layout

- `config/` — Configurations for the four environments (`sandbox`, `rehearsal`, `qq_acceptance`, `production`), `llm.toml`, and `runtime.toml`.
- `src/human/` — Core clock/events, persona packs (`characters/`), body & world engines, memory domain & retrieval (`memory/`), social relationship/mood/offense/proactive domain (`social/`), private/group chat minds, LLM & local ONNX embedder layer, runtime `Life` loop (`world_jobs` / `memory_jobs` / `social_jobs`), PostgreSQL store & migrations (`0001`–`0008`), and `humanctl` CLI.
- `tests/` — Stratified into `unit/`, `db/`, `scenario/`, `live/`, and `fixtures/`.
- `docs/` — Architecture, product specs, character sheets, research notes, and milestone archives (`docs/archive/`).

## Releases

- **`v0.4.0`** (latest) — Milestone M5: Unified user/NPC social relationship engine & PostgreSQL persistence (`0008_social.sql`), habit-based incremental neglect & busy-excuse exemptions, flattery diminishing returns, relative betrayal trust-ceiling recovery, atomic single-partner romantic exclusivity with three-stage send gating, preemptive `offense_check` & receipt-bound two-phase blocking with cancellable delayed unfriend, 3D mood pacing (glance cadence, tone, and bound-safe split-message count budgeting), audience-safe proactive impulses with atomic first-send quotas, and `humanctl relationship`.
- **`v0.3.0`** — Milestone M4: Long-term memory domain & PostgreSQL/pgvector persistence (`0007_memory.sql`), local quantized `bge-m3` ONNX + `rjieba` hybrid retrieval (with multi-message batch fusion), full-path privacy isolation & zero-gap delivery checks, independent `memory_jobs` (Digest / Consolidate / backfill), 9-state `promise`/`care` lifecycle, staged disclosures, cross-session blank-fact consistency guard, controlled slang/contact evolution, and post-M4 live-evaluation fixes.
- **`v0.2.0`** — Milestone M3: Three-layer multi-character persona foundation, world simulation domain & PostgreSQL persistence (`0006_world.sql`), single-writer runtime alarms & world jobs, commitment & anchor attribution, dated provisioning, `0005` upgrade (`world init`), and `humanctl timeline`.
- **`v0.1.0`** — Milestones M0–M2: Core clock & database foundation, LLM routing/ledger/circuit-breaker, private chat runtime, promises & alarms, voice/manner blind-evaluation tuning, and lightweight group-chat verification.

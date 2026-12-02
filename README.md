# human

**English** | [简体中文](README.zh-CN.md)

A human-like life simulation and conversational agent runtime with a three-layer multi-character persona foundation, continuous world simulation, durable PostgreSQL state, and deterministic simulation-clock testing.

- **Current Release**: `v0.2.0` (Milestones M0–M3 completed)
- **Previous Release**: `v0.1.0` (Milestones M0–M2 foundation, LLM routing, private chat, promises, and lightweight group-chat verification)

## Highlights (`v0.2.0`)

- **Three-layer multi-character persona base**:
  1. Universal human-like chat baseline (`src/human/characters/_base/chat_manner.yaml`)
  2. Packable per-character YAML bundles (`src/human/characters/jiang-haiyi/`, loaded via `importlib.resources`)
  3. Parameterized private & group chat prompt engines with byte-locked static prefixes for cache reuse
- **Continuous world simulation**:
  - Physical body model (fatigue/sleep debt, hunger, cold, period, illness)
  - Wake-day schedules (`[start_at, end_at)`), director event pacing & cooldowns, 5 storylines, NPCs, Open-Meteo weather, and RSSHub feeds (with strict offline guards in `SIM` mode)
  - Single-writer `Life` runtime with `world_jobs`, lock-free concurrent block elaboration, reconciliation backoff, crash recovery, closed-whitelist shared self-anchors, span-aligned split-message attribution, and commitment tracking
- **Dated provisioning & timeline inspection**:
  - `humanctl db create --as-of <YYYY-MM-DD|ISO>` for sandbox time-anchored databases
  - Idempotent `humanctl world init` for upgrading existing `0005` databases
  - `humanctl timeline` (strict DB read mode with historical `--date` lookup + `--preview` offline fast-forward)

## Local Setup

Prepare `uv`-managed CPython 3.12, Docker, and the local `pgvector/pgvector:0.8.2-pg16` image. Configure passwords in `.env` following `.env.example` (PostgreSQL admin, sandbox, and rehearsal accounts). Calling live models also requires `OPENDESIGN_API_KEY`.

```sh
make install
make db-up
uv run humanctl db create --config config/sandbox.toml
uv run humanctl status
```

Use `make db-down` to stop PostgreSQL while preserving data volumes. Select an environment via `--config` or `HUMAN_CONFIG` (defaults to sandbox).

### Dated Provisioning, Upgrade & Timeline

```sh
# Create a sandbox database fast-forwarded to a specific Beijing date/time
uv run humanctl db create --config config/sandbox.toml --as-of 2026-12-13

# Upgrade an existing 0005 database and idempotently seed world tables
uv run humanctl db migrate --config config/sandbox.toml
uv run humanctl world init --config config/sandbox.toml

# Inspect persisted world timeline (read-only DB mode; errors on DB failure)
uv run humanctl timeline --config config/sandbox.toml --date 2026-12-13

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
- `src/human/` — Core clock/events, persona packs (`characters/`), body & world engines, private/group chat minds, LLM layer, runtime `Life` loop, PostgreSQL store & migrations (`0001`–`0006`), and `humanctl` CLI.
- `tests/` — Stratified into `unit/`, `db/`, `scenario/`, `live/`, and `fixtures/`.
- `docs/` — Architecture, product specs, character sheets, research notes, and milestone archives (`docs/archive/`).

## Releases

- **`v0.2.0`** (latest) — Milestone M3: Three-layer multi-character persona foundation, world simulation domain & PostgreSQL persistence (`0006_world.sql`), single-writer runtime alarms & world jobs, commitment & anchor attribution, dated provisioning, `0005` upgrade (`world init`), and `humanctl timeline`.
- **`v0.1.0`** — Milestones M0–M2: Core clock & database foundation, LLM routing/ledger/circuit-breaker, private chat runtime, promises & alarms, voice/manner blind-evaluation tuning, and lightweight group-chat verification.

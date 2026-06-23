# Sculpt API Walking Skeleton

This package implements a deterministic thin vertical slice of the §4.2→§4.3 recommendation flow from [DESIGN_REFERENCE.md](../DESIGN_REFERENCE.md): run `python3 -m venv .venv && ./.venv/bin/python -m pip install -e ".[dev]"`, then start the API with `./.venv/bin/uvicorn sculpt_api.api.app:app --reload` (serves `POST /v1/recommend` and stub `POST /v1/outcome`), and run tests with `./.venv/bin/python -m pytest -q`; the engine is pure (`sculpt_api/engine/`) and the API layer (`sculpt_api/api/`) only handles HTTP/schema/state plumbing.

## Running the backend for the app (C-WIRE-1)

For the Expo / React-Native demo, run the backend locally and point the app at it:

```bash
./.venv/bin/uvicorn sculpt_api.api.app:app --reload
```

- **Base URL:** `http://localhost:8000` (the iOS simulator reaches the host on `localhost`).
- **CORS:** all origins are allowed (localhost-only demo; no credentials).
- **App-facing read surfaces:**
  - `GET /v1/exercises` — the catalogue exercise library (id, derived display name, default
    intensity, muscle contribution, primary muscles, swap candidates) for building plans.
  - `GET /v1/users` — the demo personas (`u_seed_recovered`, `u_seed_underrecovered`,
    `u_seed_incycle`) for the picker.
  - `GET /v1/users/{id}` — one persona plus a representative morning `Observations` payload and the
    next free timeline `day` (continue the seeded history, don't collide with it).
- **Seed-on-startup:** at boot, each persona's multi-week training history is replayed through the
  real `/v1/recommend` → `/v1/outcome` path so the demo starts with *learned* EKF fatigue, C-POOL
  recovery rates, and a personalised sleep-need estimate (not a cold default). State is in-memory and
  rebuilt on every boot (no SQLite); the replay re-warms the BOCPD detector, so a restart never
  surfaces a spurious change-point on the first call.

## Editing the demo profiles (C-PROFILES)

You can change a profile and watch the recommendation **and its reasoning** change. There are two
edit loops:

- **Fast — no restart (per-request override).** `POST /v1/recommend` with a custom `observations`
  body (or use the app's manual *Observations* screen) overrides the seeded morning vector for that
  one call. Send the same persona + plan twice with well-rested vs poor-sleep/low-HRV observations and
  the `suggestions[].action` and `explanation` change instantly. Use this for live demos.
- **Baseline / history — needs a restart.** Edit
  [`sculpt_api/api/personas.py`](sculpt_api/api/personas.py) — the single, commented, declarative file
  holding each persona's baseline observations (sleep hours, HRV, resting-HR, strain…), training
  intent (`morning_recovery`, `rpe`), scenario label, and the replayed training-history pattern
  (`SESSION_EXERCISES`, `SESSION_GAP_DAYS`, `NUM_SESSIONS`, …). Save and restart the backend
  (`uvicorn … --reload` restarts on save); the startup replay re-derives the learned state from the
  new baselines, so the seeded recommendation changes. (Example: dropping Maya's `sleep_hours` 8.0→4.5
  with low HRV/recovery moves her systemic_R 0.86→0.40 and her squat@1.0 suggestion KEEP→DEFER.)
  Adding a fourth `Persona(...)` to the list makes it appear in `GET /v1/users` and the app picker.

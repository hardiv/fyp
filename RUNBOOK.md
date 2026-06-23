# RUNBOOK — driving the Sculpt demo (macOS)

Two copy-pasteable walkthroughs:

- **Workflow A — backend only.** See the recommendation **and its reasoning**, and the edit-and-see
  loop, via **two reproducible scripts** (no curl walls). *Every command below was run and its real
  output pasted.*
- **Workflow B — app end-to-end** (Expo on the iOS Simulator). Log in as a persona (or admin) and see
  recommendations on screen. *The backend contract + every screen's API calls are verified here by the
  smoke suites (run, output pasted); the one step not run in this environment is the Expo Simulator GUI
  itself — its commands are given.*

Repo root: `/Users/hardivhk/_code/Imperial/Fourth Year/FYP/` (note the space in `Fourth Year` — keep the
quotes in the `cd` commands).

Prerequisites (one-time): backend deps in the venv
(`cd "…/FYP/sculpt_api" && python3 -m venv .venv && ./.venv/bin/python -m pip install -e ".[dev]"`);
for the app, `cd "…/FYP/sculpt_frontend" && npm install`. The demo scripts and smokes are
**pure-stdlib / node built-ins** — nothing else to install (no `jq`, no `curl`).

---

## Workflow A — backend only (recommendation + reasoning, edit-and-see)

### A0. Start the backend

```bash
cd "/Users/hardivhk/_code/Imperial/Fourth Year/FYP/sculpt_api"
./.venv/bin/uvicorn sculpt_api.api.app:app --reload
```

Serves on **`http://localhost:8000`**. Boot ends with `INFO:     Application startup complete.` At
startup each persona's ~3-week history is replayed through the real `/v1/recommend` → `/v1/outcome`
path, so the model starts *adapted* (learned fatigue / recovery-rate / sleep-need state), not cold.
Leave it running; use a second terminal for the scripts below.

### A1. Recommendation + reasoning for a profile — `demo_recommend.py`

One script lists the profiles, builds a plan from the live exercise library, calls `/v1/recommend`, and
prints the **action AND the reasoning** (`action`, `explanation.text`, cited `contributions` with their
`voice`) exactly as the backend returns them. (`--reseed` resets to a clean slate first.)

```bash
cd "/Users/hardivhk/_code/Imperial/Fourth Year/FYP/sculpt_api"
./.venv/bin/python scripts/demo_recommend.py --reseed
```

```
PROFILES (GET /v1/users)
  u_seed_recovered         Maya — well recovered  [well_recovered] <-
  u_seed_underrecovered    Sam — under recovered  [under_recovered]
  u_seed_incycle           Lena — mid-cycle  [in_cycle]

SELECTED  Maya — well recovered  [well_recovered]   day 21
PLAN      squat@0.80, bench_press@0.78, deadlift@0.82, ohp@0.74
          (menstrual_cycle_day=19 carried in the seeded vector)

RECOMMENDATION (planning mode)
  readiness: systemic_R=0.858   session=PROCEED

  • squat        KEEP/NONE [SOFT_POLICY]
      why: Plan remains unchanged because demand fits current readiness.
      cited factors: none (no driver crosses the citation floor)
  • bench_press  KEEP/NONE [SOFT_POLICY]
      why: Plan remains unchanged because demand fits current readiness.
      cited factors: none (no driver crosses the citation floor)
  • deadlift     KEEP/NONE [SOFT_POLICY] …
  • ohp          KEEP/NONE [SOFT_POLICY] …
```

> **How to read it.** `action` is *what to do*; `explanation.text` + the ranked `contributions` (each
> with a `voice` — `SOFT_POLICY` or `HARD_CONSTRAINT`) are *why*. A KEEP on a well-recovered athlete
> legitimately cites nothing — the model only cites factors that genuinely move the decision.

The under-recovered persona shows the contrast (REDUCE with cited drivers):

```bash
./.venv/bin/python scripts/demo_recommend.py --user u_seed_underrecovered
```

```
SELECTED  Sam — under recovered  [under_recovered]   day 21
PLAN      squat@0.80, bench_press@0.78, deadlift@0.82, ohp@0.74

RECOMMENDATION (planning mode)
  readiness: systemic_R=0.445   session=PROCEED

  • squat        REDUCE/SIGNIFICANT [SOFT_POLICY]
      why: Adjustment selected because of a combination of factors, no single factor decisive: fatigue is elevated across glutes, legs and core; sleep and HRV recovery markers were both below baseline.
      cited factors (rendered verbatim, in backend order):
        - fatigue_group [SOFT_POLICY] +0.031 — fatigue is elevated across glutes, legs and core
        - sleep_group [SOFT_POLICY] +0.031 — sleep and HRV recovery markers were both below baseline
  • deadlift     REDUCE/SIGNIFICANT [SOFT_POLICY] …  (fatigue_group + sleep_group cited)
```

### A2. Edit-and-see loop — `demo_compare.py`

Same profile + plan, two morning vectors, printing how the recommendation **and the cited reasoning**
differ. This is the loop the app's manual *Observations* screen drives.

```bash
./.venv/bin/python scripts/demo_compare.py --reseed
```

```
PROFILE  Maya — well recovered  [well_recovered]   day 21
PLAN     squat@0.90

── A: WELL-RESTED (seeded vector) ──
  readiness: systemic_R=0.858   session=PROCEED
  • squat  KEEP/NONE [SOFT_POLICY]
      why: Plan remains unchanged because demand fits current readiness.

── B: POOR SLEEP / LOW HRV ──
  readiness: systemic_R=0.227   session=PROCEED
  • squat  REDUCE/SIGNIFICANT [SOFT_POLICY]
      why: Adjustment selected because of a combination of factors, no single factor decisive: sleep and HRV recovery markers were both below baseline; fatigue is elevated across core, glutes and legs.

── DIFF ──
  systemic_R: 0.858  →  0.227   (-0.631)
  action:     KEEP/NONE  →  REDUCE/SIGNIFICANT
  cited:      none  →  ['sleep_group', 'fatigue_group']
```

### A3. The §7 cycle flagship — `demo_compare.py --isolate-cycle`

Maya is female and her cycle is **luteal at the demo day**. With the SAME poor-sleep vector, the only
difference being whether a luteal cycle day is present, the luteal phase **amplifies the sleep-deficit
cost** — readiness drops and the cited reasoning re-ranks to make sleep the sole decisive driver:

```bash
./.venv/bin/python scripts/demo_compare.py --isolate-cycle
```

```
── A: POOR SLEEP, peak-luteal cycle day ──
  readiness: systemic_R=0.215
  • squat  REDUCE/SIGNIFICANT [SOFT_POLICY]
      why: Adjustment selected because sleep and HRV recovery markers were both below baseline.
      cited: sleep_group   (sleep alone is decisive)

── B: POOR SLEEP, no cycle channel ──
  readiness: systemic_R=0.282
  • squat  REDUCE/SIGNIFICANT [SOFT_POLICY]
      why: Adjustment selected because of a combination of factors … fatigue … sleep …
      cited: fatigue_group, sleep_group

── DIFF ──
  systemic_R: 0.215  →  0.282   (+0.067)
  cited:      ['sleep_group']  →  ['fatigue_group', 'sleep_group']
```

(The same script accepts `--user u_seed_incycle` for Lena, the mid-cycle persona.)

### A4. The persistent baseline loop — edit `personas.py`, restart

A2/A3 are the **instant** per-request loop. For a **persistent** baseline change, edit the single,
commented profile file **`sculpt_api/sculpt_api/api/personas.py`** (e.g. change Maya's baseline
`observations` / `morning_recovery`, or her `sex`/`has_cycle`), save — with `--reload` the server
restarts and re-derives the seeded state — then re-run `demo_recommend.py` to see the new baseline.
**Revert the file** to restore the shipped demo. The catalogue/engine rules are never touched by either
loop.

> **Reproducibility.** The scripts call `/v1/recommend` only (read-only — it never persists), so they
> are repeatable. `--reseed` (a guarded local-dev endpoint, `POST /v1/dev/reseed`) resets the in-memory
> learned state and replays the seed, for a clean slate when the store has accumulated committed
> sessions.

---

## Workflow B — app end-to-end (log in as a persona, see recommendations on screen)

The demo app is the **Expo / React-Native** app at `sculpt_frontend/`. The demo path is the **iOS
Simulator**, which needs **no HealthKit** — each persona supplies a **mock wearable vector** behind the
`HealthDataSource` facade. (HealthKit is used only by the "admin" user and is device-only.)

### B0. Start the backend (same as A0)

```bash
cd "/Users/hardivhk/_code/Imperial/Fourth Year/FYP/sculpt_api"
./.venv/bin/uvicorn sculpt_api.api.app:app --reload
```

### B1. Point the app at the backend + verify the wiring (no UI)

The base URL resolves from `EXPO_PUBLIC_SCULPT_API_BASE_URL`, then `app.json`'s
`extra.sculptApiBaseUrl`, then the default **`http://localhost:8000`** (the Simulator reaches the host
on `localhost`; a physical device needs the host LAN IP via the env var). Optional explicit config:
`cp .env.example .env`.

**Verify the wiring without the UI** — one consolidated smoke suite hits the *live backend* with the
exact calls each screen makes. Each sub-suite **reseeds first**, so the run is reproducible regardless
of order:

```bash
cd "/Users/hardivhk/_code/Imperial/Fourth Year/FYP/sculpt_frontend"
npm run typecheck   # tsc --noEmit, clean
npm run smoke       # smoke-api + smoke-session + smoke-observations (each reseeds first)
```

Real output (backend on localhost:8000):

```
✓ SMOKE GREEN — 35 assertions passed
  recommend: action=REDUCE voice=SOFT_POLICY systemic_R=0.445
  outcome: changepoint=[] updated_keys=[recovery_rates]

✓ SESSION SMOKE GREEN — 11 assertions passed
  planning squat: KEEP/NONE voice=SOFT_POLICY
  live squat:     REDUCE/SIGNIFICANT voice=HARD_CONSTRAINT   <- the guardrail beat

✓ OBSERVATIONS SMOKE GREEN — 14 assertions passed
  A) seeded systemic_R=0.858   B) manual systemic_R=0.155 (sleep 4.5h, hrv 40, rhr 64)
     decision A=PROCEED(0.395) B=DEFER(0.071)
```

(The individual suites are still available: `npm run smoke-api`, `npm run smoke-session`,
`npm run smoke-observations`.)

### B2. Run the app on the iOS Simulator

> Not executed in this write-up environment (no Simulator GUI here); commands below are the standard
> Expo path. The backend + contract they depend on are verified in B1.

```bash
cd "/Users/hardivhk/_code/Imperial/Fourth Year/FYP/sculpt_frontend"
npm run ios          # = expo start --ios ; boots the iOS Simulator and the dev client
# or: npm start  then press  i  to open iOS  (or scan the QR with Expo Go on a device)
```

### B3. Walk the demo loop on screen

1. **Log in.** The app lands on a **login screen listing the personas** (Maya / Sam / Lena, from
   `GET /v1/users`) plus an **"admin (your own profile)"** button.
   - **Tap a persona** → you are logged in as them; the session runs on their **mock wearable vector**
     (no HealthKit).
   - **Tap admin** → your own profile, driven by **HealthKit** (manual-entry fallback on the
     Simulator), starting **cold** (day 1, no seeded history). Verified live (`u_admin`, day 1, manual
     vector): planning `systemic_R=0.792`, `KEEP`, faithful text, `PROCEED`.
2. **Enter today's readings.** On the Workouts tab tap **Enter today's readings** → the screen
   pre-fills the wearable channels from the active source (persona → its mock vector; admin → Apple
   Health / blank). Edit sleep / HRV / RHR to override the morning vector (the edit-and-see loop;
   B1's `smoke-observations` proves it reaches the engine: Maya `0.858 → 0.155`). Non-wearable channels
   (cycle day, nutrition, strain, injury) carry forward unchanged — so Maya/Lena's **cycle channel**
   flows to `/v1/recommend`.
3. **Start the session** → see the suggestion + its explanation rendered — `explanation.text` and the
   ranked `contributions` with their `voice`, **verbatim** (never re-ranked or paraphrased).
4. **Log sets** → the next prescription and reasoning update live.
5. **Guardrail beat:** as Maya, log three hard squat sets → the next squat suggestion becomes a
   **HARD_CONSTRAINT REDUCE** (`overload_risk`) — same as `smoke-session`.
6. **Finish** → commit (`POST /v1/outcome`); the learned state (sleep-need, recovery rates) updates.
7. **Switch persona:** Settings → **Switch user / log out** returns to the login screen to pick another
   identity.

To change a profile's **baseline** for the app demo, edit `sculpt_api/api/personas.py` and restart the
backend (A4) — the app picks up the new seeded state on its next `GET /v1/users/{id}`.

---

## Condensed start commands

| | command |
|---|---|
| **Backend** (both workflows) | `cd "/Users/hardivhk/_code/Imperial/Fourth Year/FYP/sculpt_api" && ./.venv/bin/uvicorn sculpt_api.api.app:app --reload` |
| **Workflow A** (reasoning) | `./.venv/bin/python scripts/demo_recommend.py --reseed` · edit-and-see: `./.venv/bin/python scripts/demo_compare.py` · cycle: `… demo_compare.py --isolate-cycle` |
| **App** (Workflow B) | `cd "…/sculpt_frontend" && npm run ios` |
| **Verify wiring** (no UI) | `cd "…/sculpt_frontend" && npm run typecheck && npm run smoke` |
| **Edit profiles** | per-request: the manual *Observations* screen / `demo_compare.py` (instant) · baseline: edit `sculpt_api/api/personas.py` + restart |

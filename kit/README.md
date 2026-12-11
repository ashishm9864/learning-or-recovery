# Decisive-experiment kit (Task 8)

This folder holds a browser task that runs the rest schedule recommended by this project, plus the scripts that analyse its output. The kit is for a **future** study. The preprint contains no data collected with it. Runs by the author on their own computer are software checks, not data.

| Part | Where |
|---|---|
| Browser task (jsPsych 8) | `kit/task/` (`index.html`, `experiment.js`, `kit.js`, `kit.css`, generated `schedule.js`) |
| Preregistration draft (OSF template) | `docs/preregistration.md` (generated from `docs/preregistration.src.md`) |
| Analysis of the task's files | `python -m src.kit_analysis DATA_DIR` |
| Synthetic files for testing | `python -m src.kit_simulate OUT_DIR` |
| Check of false positives and power | `python -m src.kit_validate` (plan: `analysis_plan/08_kit_validation.md`) |
| Phone, guitar or MIDI-keyboard pilot | `read_onsets_csv` in `src/data_preprocess.py` (below) |

## The task

- **Design.** The schedule is the recommended design of Task 3 (`docs/recommended_protocol.md`):
  - 40 blocks of 5 correct sequences of 4-1-3-2-4;
  - rests of 2, 10, 30, 60 and 120 s;
  - 4 arms that place the same rests in rotated orders;
  - about 30 minutes in all.
- **Where the schedule comes from.** `src/kit_build.py` writes `schedule.js` from `results/task3_selected.json`. Never edit it by hand.
- **What is logged.**
  - every key press, with its event time in ms from the start of the session;
  - the start and end of every block and every rest;
  - presses during rests and during the key check (these are logged but not scored).
- **End of a block.** A block ends at the 5th correct sequence, or after 60 s if that comes first. The task finds correct sequences online with the same rule the analysis uses (`scan_block`). The analysis does not trust the online count: it rescans the logged keys itself.
- **Identifiers.** A recruitment ID passed as `participant=` (or Prolific's `PROLIFIC_PID`) is stored only as a SHA-256 hash, and only in a secure context (https or localhost). The analysis replaces even the hash with a code such as K001 before writing anything.

### URL parameters

| Parameter | Meaning |
|---|---|
| `arm=1`…`4` | The counterbalancing arm. Give each arm its own study link, or rotate arms, so the arms fill equally. Without it, the arm is drawn at random and recorded as `arm_source=random`. |
| `participant=ID` | A recruitment ID (only its hash is stored). |
| `demo=1` | 3 short blocks (2 sequences each, rests of 2 and 3 s), for checking the software. |
| `save=none` | Do not download the file. The result stays in `window.KIT_RESULT`. |
| `bar=0` | No progress bar during rests. |

### Running it

- **Locally.** Run `python3 -m http.server 8765 --directory kit/task`, then open `http://localhost:8765/?demo=1`.
- **Files it loads.** The page loads jsPsych 8.4.0 and one plugin from jsDelivr, pinned with Subresource Integrity hashes. To run without internet, download those same files and change the three URLs in `index.html`.
- **Online.** Any static host works (GitHub Pages, Pavlovia, JATOS, Cognition.run). By default, the data file is downloaded to the participant's computer. To send it to a server instead, define `window.KIT_ON_FINISH = function (csv, meta) { … }` before `experiment.js` loads. For example, on JATOS: `jatos.submitResultData(csv).then(jatos.endStudy)`. This hook has not been tested on any platform.
- **Before collecting data:**
  - register `docs/preregistration.md` on OSF;
  - get ethics approval;
  - pilot the 2 s rests.

### Output file

One CSV per session, one row per event:

`kit_version, schedule, session, started, participant, arm, arm_source, block, phase, event, key, t_ms, rest_scheduled_s`

- **phase:**
  - `setup`: the key check;
  - `task`: the blocks;
  - `rest`: the rests.
- **event:**
  - `block_start` and `block_end`;
  - `rest_start` and `rest_end`;
  - `key` and `key_repeat`.
- **The measured rest before block b** is the time from the end of block b − 1 to the start of block b.

An example from an automated demo run (no person involved) is `tests/fixtures/kit_demo_session.csv`.

## The analysis

```bash
.venv/bin/python -m src.kit_analysis path/to/files --out path/to/analysis
```

The analysis follows `docs/preregistration.md` exactly:
1. **Sessions.** Only the first session per participant is kept, and incomplete and demo sessions are dropped.
2. **Scoring.** Sequences are scored with the project's rules. Participants with fewer than 40 scored sequences are excluded.
3. **Primary test.** The likelihood ratio of Hyb_RI2_R1 against On_RI2_R1, fitted to the group mean of each arm. It is calibrated with B = 1,000 data sets simulated from the fitted no-offline model, rising to 4,000 if p is within Monte Carlo error of 0.05.
4. **Estimate.** G60 and the gain over a 60 s rest, with an interval from 500 resamples of participants. This estimate is descriptive: in simulation it is too low, so do not read its upper limit as a bound (see the preregistration, *Sample size rationale*).
5. **Secondary test.** The same test with one-timescale RI.

**Outputs:**
- `kit_report.md`;
- `kit_results.json`;
- `kit_sequences.csv` (anonymous codes only);
- checkpoints, so a stopped run resumes.

At the planned size (128 people), a run takes a few minutes on a laptop. The script never writes to `data/` or `results/`.

## Pilot with a phone, guitar or MIDI keyboard

Write one CSV with the columns `participant, block, event, t, id`:
- `event` is `block_start`, `onset` or `block_end`;
- `t` is in seconds;
- `id` is the note, string or key.

Optional columns are `condition` and `rest_scheduled`. Put `block_start` at the real go signal and `block_end` when playing stops, so that the measured rests are right. Then:

```python
from src import data_preprocess as DP
ev = DP.read_onsets_csv("pilot.csv")
seq = DP.events_to_sequences(ev, "pilot", pattern=("E2", "A2", "D3", "A2", "E2"))
seq, dropped = DP.apply_qc(seq, {"pilot": 40})
```

- **Rest lengths.** Use at least three clearly different rest lengths.
- **Timing accuracy.** To study timing accuracy instead of speed, replace `y` with the timing error. It must be positive and fall with practice.
- **Latency.** Measure the device's audio latency jitter first, because it adds directly to the noise.

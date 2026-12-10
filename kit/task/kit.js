/* Sequence-tapping kit (Task 8).
 *
 * - SequenceScanner: online twin of scan_block() in src/data_preprocess.py (greedy,
 *   non-overlapping); it decides when a block has its planned number of correct sequences.
 * - toCSV / eventRows: the output format read by src/data_preprocess.read_kit_csv.
 * - jsPsychTapBlock, jsPsychRest: two jsPsych 8 plugins (defined only in the browser).
 *
 * Every keydown is logged with its event time (performance.now() clock, ms from session start).
 * The analysis never trusts the online count: it rescans the logged keys itself.
 */
(function (root) {
  "use strict";

  class SequenceScanner {
    constructor(pattern) {
      this.pattern = pattern.map(String);
      this.keys = [];
      this.lastEnd = -1;   // index of the last key of the last correct sequence
      this.count = 0;
    }
    /** Add one key; return true if it completes a correct sequence. */
    push(key) {
      this.keys.push(String(key));
      const L = this.pattern.length, j = this.keys.length - 1, i = j - L + 1;
      if (i < 0 || i <= this.lastEnd) return false;
      for (let q = 0; q < L; q++) if (this.keys[i + q] !== this.pattern[q]) return false;
      this.lastEnd = j;
      this.count += 1;
      return true;
    }
  }

  const COLUMNS = ["kit_version", "schedule", "session", "started", "participant", "arm", "arm_source",
                   "block", "phase", "event", "key", "t_ms", "rest_scheduled_s"];

  function csvEscape(v) {
    const s = v === undefined || v === null ? "" : String(v);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function toCSV(rows) {
    const lines = [COLUMNS.join(",")];
    for (const r of rows) lines.push(COLUMNS.map((c) => csvEscape(r[c])).join(","));
    return lines.join("\n") + "\n";
  }

  /** Flatten the trial data of a session into one row per event. */
  function eventRows(trials, meta) {
    const rows = [];
    for (const tr of trials) {
      if (!tr.kit_events) continue;
      for (const e of tr.kit_events) {
        rows.push(Object.assign({}, meta, {
          block: tr.kit_block, phase: tr.kit_phase, event: e.event, key: e.key,
          t_ms: e.t_ms.toFixed(2), rest_scheduled_s: tr.kit_rest_before,
        }));
      }
    }
    return rows;
  }

  /** Event time in ms on the performance.now() clock (some old browsers give epoch ms). */
  function eventTime(e) {
    const ts = e && e.timeStamp;
    return ts && ts > 0 && ts < 1e11 ? ts : performance.now();
  }

  const api = { SequenceScanner, toCSV, eventRows, csvEscape, COLUMNS };

  if (typeof root.jsPsychModule !== "undefined") {
    const P = root.jsPsychModule.ParameterType;

    class TapBlockPlugin {
      constructor(jsPsych) { this.jsPsych = jsPsych; }
      trial(display, trial) {
        const sc = new SequenceScanner(trial.pattern);
        const events = [];
        const L = trial.pattern.length;
        let done = false, since = 0, timer = null;
        display.innerHTML =
          '<div class="kit-go">' + trial.prompt + '</div>' +
          '<div class="kit-seq">' + trial.pattern.join("&nbsp;&nbsp;") + "</div>" +
          '<div class="kit-dots" id="kit-dots"></div>';
        const dots = display.querySelector("#kit-dots");
        const draw = () => { dots.textContent = "● ".repeat(since % (L + 1)).trim(); };
        const tStart = performance.now();
        events.push({ event: "block_start", key: "", t_ms: tStart - trial.t0 });
        const finish = (timedOut, tEnd) => {
          if (done) return;
          done = true;
          document.removeEventListener("keydown", onKey);
          clearTimeout(timer);
          events.push({ event: "block_end", key: "", t_ms: tEnd });
          display.innerHTML = "";
          this.jsPsych.finishTrial({
            kit_block: trial.block, kit_phase: trial.phase, kit_rest_before: trial.rest_before,
            kit_events: events, n_correct: sc.count, timed_out: timedOut,
          });
        };
        const onKey = (e) => {
          if (done) return;
          const te = eventTime(e);
          if (te < tStart) return;      // the key that ended the previous screen, still propagating
          const t = te - trial.t0;
          if (e.repeat) { events.push({ event: "key_repeat", key: e.key, t_ms: t }); return; }
          events.push({ event: "key", key: e.key, t_ms: t });
          if (e.key.length === 1) e.preventDefault();
          since = sc.push(e.key) ? 0 : since + 1;
          draw();
          if (sc.count >= trial.n_sequences) finish(false, t);
        };
        document.addEventListener("keydown", onKey);
        timer = setTimeout(() => finish(true, performance.now() - trial.t0), trial.max_duration_s * 1000);
      }
    }
    TapBlockPlugin.info = {
      name: "kit-tap-block", version: "1.0.0",
      parameters: {
        pattern: { type: P.INT, array: true, default: [4, 1, 3, 2, 4] },
        n_sequences: { type: P.INT, default: 5 },
        max_duration_s: { type: P.FLOAT, default: 60 },
        block: { type: P.INT, default: 0 },
        phase: { type: P.STRING, default: "task" },
        rest_before: { type: P.FLOAT, default: 0 },
        t0: { type: P.FLOAT, default: 0 },
        prompt: { type: P.HTML_STRING, default: "GO" },
      },
      data: {
        kit_block: { type: P.INT }, kit_phase: { type: P.STRING }, kit_rest_before: { type: P.FLOAT },
        kit_events: { type: P.COMPLEX, array: true }, n_correct: { type: P.INT }, timed_out: { type: P.BOOL },
      },
    };

    class RestPlugin {
      constructor(jsPsych) { this.jsPsych = jsPsych; }
      trial(display, trial) {
        const events = [];
        const ms = trial.duration_s * 1000;
        display.innerHTML =
          '<div class="kit-rest">Rest</div><div class="kit-hint">Keep your hands still.</div>' +
          (trial.show_bar ? '<div class="kit-bar"><div class="kit-fill" id="kit-fill"></div></div>' : "");
        const fill = display.querySelector("#kit-fill");
        if (fill) {
          fill.style.transition = "width " + trial.duration_s + "s linear";
          requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = "100%"; }));
        }
        const tStart = performance.now();
        events.push({ event: "rest_start", key: "", t_ms: tStart - trial.t0 });
        const onKey = (e) => {
          if (eventTime(e) < tStart) return;
          events.push({ event: e.repeat ? "key_repeat" : "key", key: e.key, t_ms: eventTime(e) - trial.t0 });
        };
        document.addEventListener("keydown", onKey);
        setTimeout(() => {
          document.removeEventListener("keydown", onKey);
          events.push({ event: "rest_end", key: "", t_ms: performance.now() - trial.t0 });
          display.innerHTML = "";
          this.jsPsych.finishTrial({ kit_block: trial.block, kit_phase: "rest", kit_rest_before: trial.duration_s,
                                     kit_events: events });
        }, ms);
      }
    }
    RestPlugin.info = {
      name: "kit-rest", version: "1.0.0",
      parameters: {
        duration_s: { type: P.FLOAT, default: 10 },
        block: { type: P.INT, default: 0 },
        t0: { type: P.FLOAT, default: 0 },
        show_bar: { type: P.BOOL, default: true },
      },
      data: {
        kit_block: { type: P.INT }, kit_phase: { type: P.STRING }, kit_rest_before: { type: P.FLOAT },
        kit_events: { type: P.COMPLEX, array: true },
      },
    };

    root.jsPsychTapBlock = TapBlockPlugin;
    root.jsPsychRest = RestPlugin;
  }

  root.KitCore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);

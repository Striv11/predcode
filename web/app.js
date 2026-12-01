import { loadWasm, Predictor, step, NOTES, FREQS, PRESETS } from "./predcode.mjs";

const $ = (id) => document.getElementById(id);
const STEPS = 16;
let melody = PRESETS["Scale up/down"].slice();
let model = null, wasm = null, timer = null, pos = 0, history = [], passBits = [], passes = 0;
let actx = null;

function fail(msg) { const e = $("err"); e.textContent = msg; e.hidden = false; }

// Piano roll
const cells = [];
const roll = $("roll");
NOTES.forEach((name, r) => {
  const lab = document.createElement("span"); lab.className = "lab"; lab.textContent = name; roll.append(lab);
  for (let s = 0; s < STEPS; s++) {
    const b = document.createElement("button");
    b.setAttribute("aria-label", `${name}, step ${s + 1}`);
    b.addEventListener("click", () => { melody[s] = r; $("preset").value = ""; drawRoll(); blip(r); });
    roll.append(b); (cells[r] ??= [])[s] = b;
  }
});
function drawRoll() {
  cells.forEach((row, r) => row.forEach((b, s) => {
    b.setAttribute("aria-pressed", melody[s] === r ? "true" : "false");
    b.classList.toggle("now", timer !== null && s === pos);
  }));
}

// Probability bars
const bars = $("bars");
const fills = NOTES.map((n) => {
  const l = document.createElement("span"); l.textContent = n;
  const t = document.createElement("div"); t.className = "track";
  const f = document.createElement("div"); f.className = "fill"; t.append(f);
  const v = document.createElement("span"); v.textContent = "0%";
  bars.append(l, t, v); return { f, v };
});
function drawBars(probs, actual) {
  fills.forEach(({ f, v }, i) => {
    f.style.width = `${(probs[i] * 100).toFixed(1)}%`;
    f.classList.toggle("actual", i === actual);
    v.textContent = `${Math.round(probs[i] * 100)}%`;
  });
}

// Sparkline
const cv = $("spark");
function drawSpark() {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.body);
  const max = Math.log2(NOTES.length);
  g.strokeStyle = css.getPropertyValue("--line"); g.beginPath(); g.moveTo(0, h - 0.5); g.lineTo(w, h - 0.5); g.stroke();
  const pts = history.slice(-240);
  if (!pts.length) return;
  g.strokeStyle = css.getPropertyValue("--accent"); g.lineWidth = 2; g.beginPath();
  pts.forEach((b, i) => {
    const x = pts.length === 1 ? 0 : (i / (pts.length - 1)) * w, y = h - 4 - Math.min(b / max, 1) * (h - 8);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
}
addEventListener("resize", drawSpark);

// Audio
function blip(row) {
  try {
    actx ??= new AudioContext();
    const o = actx.createOscillator(), g = actx.createGain();
    o.type = "triangle"; o.frequency.value = FREQS[row];
    g.gain.setValueAtTime(0.2, actx.currentTime); g.gain.exponentialRampToValueAtTime(0.001, actx.currentTime + 0.3);
    o.connect(g).connect(actx.destination); o.start(); o.stop(actx.currentTime + 0.3);
  } catch { /* audio is optional */ }
}

function tick() {
  const sym = melody[pos];
  const { probs, bits } = step(model, sym);
  history.push(bits); passBits.push(bits);
  drawBars(probs, sym); blip(sym); drawRoll(); drawSpark();
  $("stepinfo").textContent = `(step ${pos + 1}, ${bits.toFixed(2)} bits)`;
  if (++pos === STEPS) {
    pos = 0; passes++;
    const mean = passBits.reduce((a, b) => a + b, 0) / passBits.length; passBits = [];
    $("stats").textContent = `Pass ${passes}: ${mean.toFixed(2)} bits/note (guessing = ${Math.log2(NOTES.length).toFixed(2)})`;
  }
}
function setPlaying(on) {
  clearInterval(timer); timer = null;
  if (on) { $("empty").hidden = true; timer = setInterval(tick, +$("tempo").value); }
  $("play").textContent = on ? "Pause" : "Play";
  drawRoll();
}
function resetModel() {
  setPlaying(false);
  model?.free(); model = new Predictor(wasm, NOTES.length);
  history = []; passBits = []; passes = 0; pos = 0;
  $("stats").textContent = "Pass 0"; $("stepinfo").textContent = "";
  drawBars(new Float32Array(NOTES.length), -1); drawSpark();
}

Object.keys(PRESETS).forEach((k) => $("preset").append(new Option(k, k)));
$("preset").value = "Scale up/down";
$("preset").addEventListener("change", (e) => { if (e.target.value) { melody = PRESETS[e.target.value].slice(); drawRoll(); } });
$("play").addEventListener("click", () => setPlaying(timer === null));
$("reset").addEventListener("click", resetModel);
$("tempo").addEventListener("change", () => timer !== null && setPlaying(true));
addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "BUTTON" && e.key === " ") return;
  if (e.key === " " && !$("play").disabled) { e.preventDefault(); setPlaying(timer === null); }
  if (e.key === "r") resetModel();
});

drawRoll();
try {
  const res = await fetch("predcode.wasm");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  wasm = await loadWasm(await res.arrayBuffer());
  resetModel(); $("play").disabled = false;
} catch (e) {
  fail(`Could not load the WebAssembly model (${e.message}). Try reloading the page.`);
}

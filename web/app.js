import { loadWasm, Predictor, step, NOTES, FREQS, PRESETS, encodeText, symbolLabel, TEXT_VOCAB, encodeShare, decodeShare } from "./predcode.mjs";

const $ = (id) => document.getElementById(id);
const STEPS = 16;
let melody = PRESETS["Scale up/down"].slice();
let mode = "melody", textSyms = [], model = null, wasm = null, timer = null, pos = 0, history = [], passBits = [], passes = 0;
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

// Probability bars (rebuilt when the mode changes: 8 notes or 28 characters)
const bars = $("bars");
let fills = [];
const vocabSize = () => (mode === "melody" ? NOTES.length : TEXT_VOCAB);
const labelOf = (i) => (mode === "melody" ? NOTES[i] : symbolLabel(i));
function buildBars() {
  bars.replaceChildren();
  fills = Array.from({ length: vocabSize() }, (_, i) => {
    const l = document.createElement("span"); l.textContent = labelOf(i);
    const t = document.createElement("div"); t.className = "track";
    const f = document.createElement("div"); f.className = "fill"; t.append(f);
    const v = document.createElement("span"); v.textContent = "0%";
    bars.append(l, t, v); return { f, v };
  });
}
function drawBars(probs, actual) {
  fills.forEach(({ f, v }, i) => {
    f.style.width = `${(probs[i] * 100).toFixed(1)}%`;
    f.classList.toggle("actual", i === actual);
    v.textContent = `${Math.round(probs[i] * 100)}%`;
  });
}

// Internals heatmaps: one column per step, one row per hidden unit; scrolls left.
const HEAT_COLS = 60;
const heat = { state: [], error: [] };
function drawHeat(id, cols, scale) {
  const cv = $(id), n = cols.length ? cols[0].length : 0;
  const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  if (!n) return;
  const cw = w / HEAT_COLS, rh = h / n;
  cols.forEach((col, x) => col.forEach((v, y) => {
    const a = Math.min(Math.abs(v) / scale, 1);
    // diverging: accent for positive, hot for negative; opacity carries magnitude
    g.fillStyle = (v >= 0 ? accentRGB : hotRGB)(a);
    g.fillRect((x + HEAT_COLS - cols.length) * cw, y * rh, Math.ceil(cw), Math.ceil(rh));
  }));
}
function rgbaOf(name) {
  const c = document.createElement("canvas").getContext("2d");
  c.fillStyle = getComputedStyle(document.body).getPropertyValue(name).trim() || "#888";
  c.fillRect(0, 0, 1, 1);
  const [r, g, b] = c.getImageData(0, 0, 1, 1).data;
  return (a) => `rgba(${r},${g},${b},${a.toFixed(3)})`;
}
let accentRGB = () => "#888", hotRGB = () => "#888";
function refreshColors() { accentRGB = rgbaOf("--accent"); hotRGB = rgbaOf("--hot"); }
function pushHeat() {
  const { state, error } = model.internals();
  for (const [k, v] of [["state", state], ["error", error]]) {
    heat[k].push(Array.from(v)); if (heat[k].length > HEAT_COLS) heat[k].shift();
  }
  drawHeat("heat-state", heat.state, 1); drawHeat("heat-error", heat.error, 0.5);
}

// Sparkline
const cv = $("spark");
function drawSpark() {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.body);
  const max = Math.log2(vocabSize());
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
  const syms = mode === "melody" ? melody : textSyms;
  if (!syms.length) return setPlaying(false);
  const sym = syms[pos];
  const { probs, bits } = step(model, sym);
  history.push(bits); passBits.push(bits);
  drawBars(probs, sym); pushHeat(); drawSpark();
  if (mode === "melody") {
    blip(sym); drawRoll();
    $("stepinfo").textContent = `(step ${pos + 1}, ${bits.toFixed(2)} bits)`;
  } else {
    drawText();
    $("stepinfo").textContent = `(char ${pos + 1} "${symbolLabel(sym)}", ${bits.toFixed(2)} bits)`;
  }
  if (++pos === syms.length) {
    pos = 0; passes++;
    const mean = passBits.reduce((a, b) => a + b, 0) / passBits.length; passBits = [];
    const unit = mode === "melody" ? "note" : "char";
    $("stats").textContent = `Pass ${passes}: ${mean.toFixed(2)} bits/${unit} (guessing = ${Math.log2(vocabSize()).toFixed(2)})`;
  }
}
function drawText() {
  const box = $("textview"); box.replaceChildren();
  const shown = textSyms.slice(Math.max(0, pos - 40), pos + 40), start = Math.max(0, pos - 40);
  shown.forEach((sy, i) => {
    const sp = document.createElement("span"); sp.textContent = symbolLabel(sy);
    if (start + i === pos && timer !== null) sp.className = "now";
    box.append(sp);
  });
}
function setPlaying(on) {
  clearInterval(timer); timer = null;
  if (on) { $("empty").hidden = true; timer = setInterval(tick, mode === "melody" ? +$("tempo").value : 40); }
  $("play").textContent = on ? "Pause" : "Play";
  if (mode === "melody") drawRoll(); else drawText();
}
function resetModel() {
  setPlaying(false);
  model?.free(); model = new Predictor(wasm, vocabSize(), mode === "melody" ? 24 : 32);
  history = []; passBits = []; passes = 0; pos = 0; heat.state = []; heat.error = [];
  $("stats").textContent = "Pass 0"; $("stepinfo").textContent = "";
  drawBars(new Float32Array(vocabSize()), -1); drawSpark(); pushHeat();
  if (mode === "text") drawText();
}
function readText() {
  textSyms = encodeText($("text").value);
  $("play").disabled = !wasm || (mode === "text" && textSyms.length < 2);
}
function setMode(m) {
  mode = m;
  $("melody-ui").hidden = m !== "melody"; $("text-ui").hidden = m !== "text";
  $("mode").textContent = m === "melody" ? "Switch to text mode" : "Switch to melody mode";
  $("melody-opts").hidden = $("tempo-opts").hidden = m !== "melody";
  $("empty").hidden = false;
  $("empty").innerHTML = m === "melody"
    ? "Click squares to write a 16-step melody (one note per step), or pick a preset. Then press <b>Play</b>: the loop repeats and you can watch the surprise fall as it learns."
    : "Type or paste some text (a repeated phrase works best), then press <b>Play</b>. The model reads one character at a time; letters, space and one shared symbol for punctuation.";
  $("unit-h").textContent = document.querySelector(".unit").textContent = m === "melody" ? "note" : "character";
  buildBars(); readText(); if (wasm) resetModel();
}
function syncShare() {
  const h = "#" + encodeShare({ mode, melody, text: $("text").value });
  try { window.history.replaceState(null, "", h); } catch { /* sandboxed frames may forbid it */ }
}
async function copyLink() {
  syncShare();
  try { await navigator.clipboard.writeText(location.href); $("share").textContent = "Link copied"; }
  catch { $("share").textContent = "Copy the address bar"; }
  setTimeout(() => ($("share").textContent = "Share"), 2000);
}
function setTheme(t) {
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  refreshColors(); drawSpark();
  drawHeat("heat-state", heat.state, 1); drawHeat("heat-error", heat.error, 0.5);
}
function toggleTheme() {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  setTheme(dark ? "light" : "dark");
}

Object.keys(PRESETS).forEach((k) => $("preset").append(new Option(k, k)));
$("preset").value = "Scale up/down";
$("preset").addEventListener("change", (e) => { if (e.target.value) { melody = PRESETS[e.target.value].slice(); drawRoll(); } });
$("play").addEventListener("click", () => setPlaying(timer === null));
$("reset").addEventListener("click", resetModel);
$("mode").addEventListener("click", () => setMode(mode === "melody" ? "text" : "melody"));
$("theme").addEventListener("click", toggleTheme);
$("share").addEventListener("click", copyLink);
$("text").addEventListener("input", () => { readText(); if (mode === "text") { setPlaying(false); pos = 0; drawText(); } });
$("tempo").addEventListener("change", () => timer !== null && setPlaying(true));
addEventListener("keydown", (e) => {
  const t = e.target.tagName;
  if (t === "TEXTAREA" || t === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
  if (t === "BUTTON" && e.key === " ") return;
  if (e.key === " " && !$("play").disabled) { e.preventDefault(); setPlaying(timer === null); }
  if (e.key === "r") resetModel();
  if (e.key === "m") setMode(mode === "melody" ? "text" : "melody");
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => setTheme(document.documentElement.dataset.theme));

const shared = decodeShare(location.hash);
if (shared?.mode === "melody") { melody = shared.melody; $("preset").value = ""; }
if (shared?.mode === "text") $("text").value = shared.text;
drawRoll(); buildBars(); refreshColors();
if (shared) setMode(shared.mode);
try {
  const res = await fetch("predcode.wasm");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  wasm = await loadWasm(await res.arrayBuffer());
  readText(); resetModel(); $("play").disabled = false;
} catch (e) {
  fail(`Could not load the WebAssembly model (${e.message}). Try reloading the page.`);
}

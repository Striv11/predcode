// Browser end-to-end test: drives system Chromium over the DevTools protocol (no npm deps).
// Flows: load, train a melody, edit the roll, switch mode, reset. Needs the release wasm build.
import { createServer } from "node:http";
import { readFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { spawn } from "node:child_process";
import { tmpdir } from "node:os";
import { join, dirname, extname } from "node:path";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const wasmPath = join(root, "..", "target/wasm32-unknown-unknown/release/predcode.wasm");
const bin = ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"]
  .flatMap((n) => (process.env.PATH || "").split(":").map((d) => join(d, n))).find(existsSync);
if (!bin) {
  if (process.env.CI) { console.error("e2e: no Chromium found in CI"); process.exit(1); }
  console.log("e2e skipped: no Chromium found"); process.exit(0);
}

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm" };
const server = createServer((req, res) => {
  const p = req.url.split("?")[0];
  const file = p === "/predcode.wasm" ? wasmPath : join(root, p === "/" ? "index.html" : p.replace(/\.\./g, ""));
  if (!existsSync(file)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "content-type": types[extname(file)] || "application/octet-stream" }).end(readFileSync(file));
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = `http://127.0.0.1:${server.address().port}/`;

const dir = mkdtempSync(join(tmpdir(), "predcode-e2e-"));
const chrome = spawn(bin, ["--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
  `--user-data-dir=${dir}`, "--window-size=375,800", "about:blank"], { stdio: process.env.E2E_DEBUG ? "inherit" : "ignore" });
async function cleanup(code) {
  const exited = new Promise((r) => chrome.once("exit", r));
  chrome.kill(); await Promise.race([exited, new Promise((r) => setTimeout(r, 3000))]);
  server.close();
  try { rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); } catch { /* temp dir; best effort */ }
  process.exit(code);
}
const timeout = setTimeout(() => { console.error("e2e: timed out"); cleanup(1); }, 90000);

try {
  let port;
  for (let i = 0; i < 300 && !port; i++) {
    try { port = readFileSync(join(dir, "DevToolsActivePort"), "utf8").split("\n")[0]; } catch { await new Promise((r) => setTimeout(r, 100)); }
  }
  assert.ok(port, "Chromium did not expose a DevTools port");
  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0; const pending = new Map(); const pageErrors = [];
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === "Runtime.exceptionThrown") pageErrors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
  };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (expr) => {
    const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
    assert.ok(!r.result.exceptionDetails, `eval failed: ${expr}: ${JSON.stringify(r.result.exceptionDetails)}`);
    return r.result.result.value;
  };
  const until = async (expr, what, ms = 20000) => {
    const end = Date.now() + ms;
    while (Date.now() < end) { if (await ev(expr)) return; await new Promise((r) => setTimeout(r, 100)); }
    throw new Error(`timed out waiting for: ${what}`);
  };
  const key = (k) => ev(`dispatchEvent(new KeyboardEvent("keydown", { key: ${JSON.stringify(k)} })), true`);

  await send("Runtime.enable");
  await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 375, height: 800, deviceScaleFactor: 1, mobile: true });
  await send("Page.navigate", { url });

  // 1. load: model ready, no error, empty state explains what to do
  await until(`!document.getElementById("play").disabled`, "play button enabled after wasm load");
  assert.equal(await ev(`document.getElementById("err").hidden`), true, "no error banner on load");
  assert.match(await ev(`document.getElementById("empty").textContent`), /Play/);
  assert.equal(await ev(`document.documentElement.scrollWidth <= 375`), true, "no horizontal overflow at 375px");

  // 2. train a melody: fast tempo, wait for two passes, bits/note must fall
  await ev(`(() => { const t = document.getElementById("tempo"); t.value = "120"; t.dispatchEvent(new Event("change")); })()`);
  await ev(`document.getElementById("play").click()`);
  assert.equal(await ev(`document.getElementById("play").textContent`), "Pause");
  await until(`/Pass 3:/.test(document.getElementById("stats").textContent)`, "three passes", 40000);
  const bitsOf = (s) => +/: ([\d.]+) bits/.exec(s)[1];
  const stats = await ev(`document.getElementById("stats").textContent`);
  assert.ok(bitsOf(stats) < Math.log2(await ev(`document.querySelectorAll("#bars > *").length`)), `bits/note below guessing: ${stats}`);
  assert.equal(await ev(`document.getElementById("empty").hidden`), true, "empty state hides once playing");
  await ev(`document.getElementById("play").click()`);
  assert.equal(await ev(`document.getElementById("play").textContent`), "Play");

  // 3. reset clears training
  await ev(`document.getElementById("reset").click()`);
  assert.equal(await ev(`document.getElementById("stats").textContent`), "Pass 0");

  // 4. editing the roll switches the preset to Custom
  await ev(`document.querySelector('#roll button[aria-label$="step 1"]').click()`);
  assert.equal(await ev(`document.getElementById("preset").value`), "");

  // 5. switch mode with the button and the m shortcut; text mode trains
  await ev(`document.getElementById("mode").click()`);
  assert.equal(await ev(`document.getElementById("text-ui").hidden`), false);
  assert.equal(await ev(`document.getElementById("melody-ui").hidden`), true);
  await key("m");
  assert.equal(await ev(`document.getElementById("melody-ui").hidden`), false);
  await key("m");
  await key(" ");
  await until(`/Pass 2: .* bits\\/char/.test(document.getElementById("stats").textContent)`, "two text passes", 60000);
  await key(" ");
  await key("r");
  assert.equal(await ev(`document.getElementById("stats").textContent`), "Pass 0");

  // 6. theme toggle
  await ev(`document.getElementById("theme").click()`);
  assert.ok(["light", "dark"].includes(await ev(`document.documentElement.dataset.theme`)));

  // 7. shareable URL state: Share writes the hash; opening a hash restores melody and text
  await ev(`document.getElementById("share").click()`);
  assert.match(await ev(`location.hash`), /^#m=(text|melody)&/, "share writes the hash");
  await send("Page.navigate", { url: "about:blank" });
  await send("Page.navigate", { url: url + "#m=melody&n=0123456701234567" });
  await until(`!document.getElementById("play").disabled`, "reload with melody hash");
  assert.equal(await ev(`document.querySelector('#roll button[aria-label="B4, step 2"]').getAttribute("aria-pressed")`), "true");
  assert.equal(await ev(`document.getElementById("melody-ui").hidden`), false);
  await send("Page.navigate", { url: "about:blank" });
  await send("Page.navigate", { url: url + "#m=text&t=hello%20world" });
  await until(`!document.getElementById("play").disabled`, "reload with text hash");
  assert.equal(await ev(`document.getElementById("text").value`), "hello world");
  assert.equal(await ev(`document.getElementById("text-ui").hidden`), false);

  assert.deepEqual(pageErrors, [], "no uncaught page errors");
  console.log(`e2e ok: load, train (${stats.trim()}), reset, roll edit, mode switch, text train, theme, share link`);
  clearTimeout(timeout); await cleanup(0);
} catch (e) {
  console.error("e2e FAILED:", e.message); clearTimeout(timeout); await cleanup(1);
}

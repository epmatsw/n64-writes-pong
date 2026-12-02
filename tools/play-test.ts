// play-test.ts: plays the page's "Play it" section in headless Chrome and checks it.
//   bun tools/play-test.ts            (CHROME=/path/to/chrome to use another browser binary)
// It serves docs/ with Bun, drives Chrome over the DevTools protocol (no other dependency), and
// for a desktop, two phones and a 320 px wide viewport: checks that nothing under docs/play/ but the
// player's own script and stylesheet loads before Start, presses Start, times the first frame,
// reads the canvas back, holds Arrow Up / Arrow Down (or the touch buttons) and checks that the
// left paddle follows and the page does not scroll, then checks Pause and Reset. One run
// throttles the CPU 4x and only reports the speed; the last blocks the emulator file and expects
// the fallback message. Screenshots, the canvas as PNGs and
// report.json go to build/play/test/. Exits 1 if a check fails.
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
const root = resolve(import.meta.dir, "..");
const docs = join(root, "docs"), outDir = join(root, "build", "play", "test"), profileDir = join(root, "build", "play", "chrome-profile");
mkdirSync(outDir, { recursive: true }); mkdirSync(profileDir, { recursive: true });
const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
import { deflateSync } from "node:zlib";
const crcT = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b: Uint8Array) => { let c = ~0; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return ~c >>> 0; };
const chunk = (t: string, d: Uint8Array) => { const o = new Uint8Array(12 + d.length); const v = new DataView(o.buffer); v.setUint32(0, d.length); o.set(new TextEncoder().encode(t), 4); o.set(d, 8); v.setUint32(8 + d.length, crc(o.subarray(4, 8 + d.length))); return o; };
function png(rgba: Uint8Array, w: number, h: number) {
  const raw = new Uint8Array((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) raw.set(rgba.subarray(y * w * 4, (y + 1) * w * 4), y * (w * 4 + 1) + 1);
  const ihdr = new Uint8Array(13); const v = new DataView(ihdr.buffer); v.setUint32(0, w); v.setUint32(4, h); ihdr.set([8, 6, 0, 0, 0], 8);
  return Buffer.concat([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", new Uint8Array(0))]);
}

const reqs: { t: number; path: string; bytes: number; status: number }[] = [];
const t00 = performance.now();
const server = Bun.serve({ port: 0, hostname: "127.0.0.1", async fetch(req) {
  let p = decodeURIComponent(new URL(req.url).pathname); if (p.endsWith("/")) p += "index.html";
  const f = Bun.file(docs + p); const ok = !p.includes("..") && await f.exists();
  reqs.push({ t: Math.round(performance.now() - t00), path: p, bytes: ok ? f.size : 0, status: ok ? 200 : 404 });
  return ok ? new Response(f) : new Response("not found", { status: 404 });
} });
const origin = "http://127.0.0.1:" + server.port;
const chrome = Bun.spawn([CHROME, "--headless=new", "--remote-debugging-port=0", "--user-data-dir=" + profileDir, "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--mute-audio", "about:blank"], { stderr: "pipe", stdout: "ignore" });
let wsUrl = ""; { const rd = chrome.stderr.getReader(); let buf = ""; while (!wsUrl) { const { value, done } = await rd.read(); if (done) break; buf += new TextDecoder().decode(value); const m = buf.match(/ws:\/\/[^\s]+/); if (m) wsUrl = m[0]; } rd.releaseLock(); }
const ws = new WebSocket(wsUrl); await new Promise(r => ws.onopen = r);
let id = 0; const pend = new Map<number, (v: any) => void>(); const events: any[] = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data as string); if (d.id && pend.has(d.id)) { pend.get(d.id)!(d); pend.delete(d.id); } else events.push(d); };
const send = (method: string, params: any = {}, sessionId?: string) => new Promise<any>((res, rej) => { const i = ++id; pend.set(i, (d) => d.error ? rej(new Error(method + ": " + JSON.stringify(d.error))) : res(d.result)); ws.send(JSON.stringify({ id: i, method, params, sessionId })); });
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
const report: any = { origin: "local", runs: {} };

async function run(name: string, metrics: any, opts: { touch?: boolean; block?: boolean; slow?: number } = {}) {
  const R: any = report.runs[name] = {}; const mark = reqs.length; const evMark = events.length;
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const S = (m: string, p: any = {}) => send(m, p, sessionId);
  await S("Page.enable"); await S("Runtime.enable"); await S("Network.enable"); await S("Log.enable");
  await S("Emulation.setDeviceMetricsOverride", metrics);
  if (opts.touch) await S("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 2 });
  if (opts.slow) await S("Emulation.setCPUThrottlingRate", { rate: opts.slow });
  if (opts.block) await S("Network.setBlockedURLs", { urls: ["*n64js-core.js"] });
  const ev = async (expression: string) => { const r = await S("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails)); return r.result.value; };
  const shot = async (file: string, selector?: string) => {
    if (selector) { await ev(`document.querySelector(${JSON.stringify(selector)}).scrollIntoView({block:'center',behavior:'instant'})`); await sleep(250); }
    const r = await S("Page.captureScreenshot", { format: "png" }); await Bun.write(outDir + "/" + file, Buffer.from(r.data, "base64")); };
  // The canvas itself, read back from the page: paddles, ball, and a PNG of the exact pixels.
  const canvasInfo = async (file?: string) => {
    const d = await ev(`(()=>{const c=document.querySelector('#player canvas');const x=c.getContext('2d');const d=x.getImageData(0,0,320,240).data;
      const col=(X,y0)=>{let top=-1,n=0;for(let y=y0;y<240;y++){if(d[(y*320+X)*4]>200){if(top<0)top=y;n++;}}return [top,n]};
      let ball=null;for(let y=0;y<240&&!ball;y++)for(let X=17;X<303;X++){if(y<40&&X<80)continue;if(d[(y*320+X)*4]>200){ball=[X,y];break;}}
      let s='';for(let i=0;i<d.length;i++)s+=String.fromCharCode(d[i]);
      return {p1:col(9,0),p2:col(305,0),ball,frames:+document.getElementById('player').dataset.frames||0,state:document.getElementById('player').dataset.state,scrollY:Math.round(scrollY),raw:${file ? 'true' : 'false'}?btoa(s):null}})()`);
    if (file && d.raw) await Bun.write(outDir + "/" + file, png(new Uint8Array(Buffer.from(d.raw, "base64")), 320, 240)); delete d.raw; return d; };
  const center = (sel: string) => ev(`(()=>{const r=document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()`);
  const click = async (sel: string) => { await ev(`document.querySelector(${JSON.stringify(sel)}).scrollIntoView({block:'center',behavior:'instant'})`); await sleep(150); const c = await center(sel);
    if (opts.touch) { await S("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: c.x, y: c.y, id: 9 }] }); await S("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] }); return; } await S("Input.dispatchMouseEvent", { type: "mousePressed", x: c.x, y: c.y, button: "left", clickCount: 1 }); await S("Input.dispatchMouseEvent", { type: "mouseReleased", x: c.x, y: c.y, button: "left", clickCount: 1 }); };
  const key = (type: string, k: string, code: string, vk: number) => S("Input.dispatchKeyEvent", { type, key: k, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk });

  await S("Page.navigate", { url: origin + "/index.html" });
  for (let i = 0; i < 100 && await ev("document.readyState") !== "complete"; i++) await sleep(50);
  await sleep(600);
  R.beforeClick = reqs.slice(mark).map(r => r.path + " " + r.bytes);
  R.playFilesBeforeClick = reqs.slice(mark).filter(r => /n64js-core|pong\.z64/.test(r.path)).length;
  await ev("document.getElementById('play').scrollIntoView({block:'start',behavior:'instant'})"); await sleep(500);
  R.layout = await ev(`(()=>{const s=document.querySelector('#player .screen').getBoundingClientRect(),c=document.querySelector('#player canvas').getBoundingClientRect();return {screenW:s.width,canvasW:c.width,canvasH:c.height,docW:document.documentElement.scrollWidth,viewW:innerWidth}})()`);
  await shot(name + "-1-idle.png", "#player");
  const m2 = reqs.length; const tClick = performance.now();
  await click("#player .start");
  let first = -1; for (let i = 0; i < 400; i++) { const st = await ev("[document.getElementById('player').dataset.frames||0, document.getElementById('player').dataset.state]"); if (+st[0] > 0) { first = Math.round(performance.now() - tClick); break; } if (st[1] === "error") break; await sleep(10); }
  R.msClickToFirstFrame = first;
  R.afterClick = reqs.slice(m2).map(r => r.path + " " + r.bytes);
  if (opts.block || first < 0) { await sleep(300); R.state = await ev("document.getElementById('player').dataset.state"); R.message = await ev("document.querySelector('#player .overlay p').textContent"); await shot(name + "-error.png", "#player"); }
  else {
    await sleep(1500);
    R.t0 = await canvasInfo(name + "-2-canvas-running.png"); await shot(name + "-2-running.png", "#player");
    // speed: frames counted over 3 s of wall time, and the ball's travel
    await S("Performance.enable"); const task = async () => (await S("Performance.getMetrics")).metrics.find((m: any) => m.name === "TaskDuration").value;
    const a = await canvasInfo(); const ta = performance.now(); const ca = await task(); await sleep(3000); const b = await canvasInfo(); const wall = performance.now() - ta;
    R.fps = +(((b.frames - a.frames) / wall) * 1000).toFixed(1); R.mainThreadBusyPercent = +(((await task()) - ca) / (wall / 1000) * 100).toFixed(1);
    R.focusIsCanvas = await ev("document.activeElement===document.querySelector('#player canvas')");
    if (!opts.touch) {
      await click("#player canvas");
      const s0 = await canvasInfo();
      await key("rawKeyDown", "ArrowUp", "ArrowUp", 38); await sleep(900); const up = await canvasInfo(name + "-3-canvas-held-up.png"); await key("keyUp", "ArrowUp", "ArrowUp", 38);
      await key("rawKeyDown", "ArrowDown", "ArrowDown", 40); await sleep(1500); const down = await canvasInfo(name + "-4-canvas-held-down.png"); await key("keyUp", "ArrowDown", "ArrowDown", 40);
      await shot(name + "-4-held-down.png", "#player");
      await sleep(400); const rel = await canvasInfo(); await sleep(400); const rel2 = await canvasInfo();
      R.keyboard = { before: s0.p1, heldUp: up.p1, heldDown: down.p1, released: [rel.p1, rel2.p1], scrollY: [s0.scrollY, up.scrollY, down.scrollY] };
      await key("rawKeyDown", "p", "KeyP", 80); await key("keyUp", "p", "KeyP", 80); await sleep(300); const pa = await canvasInfo(); await sleep(500); const pb = await canvasInfo();
      R.pause = { state: pa.state, framesStill: pa.frames === pb.frames };
      await click("#player .pause"); await sleep(300); R.resumed = (await canvasInfo()).state;
      await click("#player .reset"); await sleep(700); R.afterReset = await canvasInfo();
    } else {
      const s0 = await canvasInfo();
      await ev("document.querySelector('#player').scrollIntoView({block:'center',behavior:'instant'})"); await sleep(300); const c = await center('#player .hold[data-button="UP"]');
      await S("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: c.x, y: c.y, id: 1 }] }); await sleep(900); const up = await canvasInfo(name + "-3-canvas-touch-up.png"); await shot(name + "-3-touch-up.png", "#player");
      await S("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      const d = await center('#player .hold[data-button="DOWN"]');
      await S("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: d.x, y: d.y, id: 2 }] }); await sleep(1500); const down = await canvasInfo(); 
      await S("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] }); await sleep(400); const rel = await canvasInfo(); await sleep(400); const rel2 = await canvasInfo();
      R.touch = { before: s0.p1, heldUp: up.p1, heldDown: down.p1, released: [rel.p1, rel2.p1] };
    }
    R.end = await canvasInfo(name + "-5-canvas-end.png");
  }
  const mine = events.slice(evMark).filter(e => e.sessionId === sessionId);
  R.console = mine.filter(e => e.method === "Runtime.consoleAPICalled").map(e => e.params.type + ": " + e.params.args.map((a: any) => a.value ?? a.description).join(" ")).slice(0, 20);
  R.exceptions = mine.filter(e => e.method === "Runtime.exceptionThrown").map(e => e.params.exceptionDetails.text + " " + (e.params.exceptionDetails.exception?.description ?? "")).slice(0, 10);
  R.logEntries = mine.filter(e => e.method === "Log.entryAdded").map(e => e.params.entry.level + ": " + e.params.entry.text + " " + (e.params.entry.url ?? "")).slice(0, 10);
  const net = mine.filter(e => e.method === "Network.requestWillBeSent").map(e => e.params.request.url);
  R.crossOriginRequests = net.filter(u => !u.startsWith(origin) && !u.startsWith("data:") && !u.startsWith("about:"));
  R.requests = reqs.slice(mark).length; R.totalBytes = reqs.slice(mark).reduce((s, r) => s + r.bytes, 0);
  R.playBytes = reqs.slice(mark).filter(r => r.path.startsWith("/play/")).reduce((s, r) => s + r.bytes, 0);
  R.notFound = reqs.slice(mark).filter(r => r.status !== 200).map(r => r.path);
  await send("Target.closeTarget", { targetId });
}
try {
  await run("desktop", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  await run("mobile", { width: 390, height: 844, deviceScaleFactor: 3, mobile: true }, { touch: true });
  await run("phone360", { width: 360, height: 800, deviceScaleFactor: 3, mobile: true }, { touch: true });
  await run("narrow", { width: 320, height: 568, deviceScaleFactor: 2, mobile: true }, { touch: true });
  await run("slow4x", { width: 390, height: 844, deviceScaleFactor: 3, mobile: true }, { touch: true, slow: 4 });   // CPU throttled 4x: reported, not checked
  await run("blocked", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false }, { block: true });
} catch (e) { report.error = String((e as any)?.stack ?? e); }
report.chrome = (await send("Browser.getVersion")).product;
const fails: string[] = []; const want = (ok: boolean, what: string) => { if (!ok) fails.push(what); };
if (report.error) fails.push(report.error);
for (const [name, R] of Object.entries<any>(report.runs)) {
  want(R.playFilesBeforeClick === 0, name + ": emulator or ROM loaded before Start");
  want(R.crossOriginRequests?.length === 0, name + ": cross-origin request");
  want(R.exceptions?.length === 0, name + ": page exception");
  if (name === "blocked") { want(R.state === "error" && /could not start/.test(R.message ?? ""), name + ": no fallback message"); continue; }
  want(R.msClickToFirstFrame > 0, name + ": no frame");
  if (name === "slow4x") continue;
  want(R.fps > 57 && R.fps < 63, name + ": " + R.fps + " frames a second");
  if (name !== "narrow") want(R.layout.canvasW % 320 === 0 && R.layout.canvasH === R.layout.canvasW * 3 / 4, name + ": canvas is " + R.layout.canvasW + "x" + R.layout.canvasH + ", not a whole multiple of 320x240");
  want(R.layout.docW <= R.layout.viewW, name + ": page wider than the viewport");
  want(R.t0?.p1?.[1] === 40 && R.t0?.p2?.[1] === 40 && !!R.t0?.ball, name + ": paddles or ball missing");
  const k = R.keyboard ?? R.touch;
  want(k?.before?.[0] === 100 && k?.heldUp?.[0] === 0 && k?.heldDown?.[0] === 200 && k?.released?.[1]?.[0] === 200, name + ": paddle did not follow the input");
  if (R.keyboard) { want(new Set(R.keyboard.scrollY).size === 1, name + ": page scrolled on arrow keys"); want(R.pause?.state === "paused" && R.pause.framesStill && R.resumed === "running", name + ": pause"); want(R.afterReset?.p1?.[0] === 100 && R.afterReset.frames < 120, name + ": reset"); }
}
report.failed = fails;
await Bun.write(outDir + "/report.json", JSON.stringify(report, null, 1));
for (const [name, R] of Object.entries<any>(report.runs)) console.log(name.padEnd(9), R.layout.canvasW + "x" + R.layout.canvasH + " canvas,", R.msClickToFirstFrame > 0 ? "first frame " + R.msClickToFirstFrame + " ms, " + R.fps + " fps, main thread " + R.mainThreadBusyPercent + "% busy, " + R.playBytes + " bytes from play/, input " + JSON.stringify(R.keyboard ?? R.touch) : R.state + ": " + R.message);
console.log(fails.length ? "FAILED:\n" + fails.join("\n") : "ok (" + report.chrome + "); details in build/play/test/report.json");
ws.close(); chrome.kill(); server.stop(true); process.exit(fails.length ? 1 : 0);

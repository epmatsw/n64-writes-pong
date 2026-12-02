// play.js: the "Play it" section of the project page. It loads nothing until Start is pressed;
// then it fetches the emulator (n64js-core.js) and the ROM (pong.z64) from this folder and runs
// the ROM at 60 frames a second, drawing its framebuffer on the canvas. Public domain.
const el = document.getElementById("player");
if (el) setup(el);

function setup(el) {
  const canvas = el.querySelector("canvas");
  const overlay = el.querySelector(".overlay");
  const startBtn = el.querySelector(".start");
  const message = el.querySelector(".overlay p");
  const status = el.querySelector(".status");
  const pauseBtn = el.querySelector(".pause");
  const resetBtn = el.querySelector(".reset");
  const screen = el.querySelector(".screen");
  const base = new URL(".", import.meta.url);
  const FRAME_MS = 1000 / 60;

  let core = null, rom = null, machine = null, ctx = null, image = null;
  let raf = 0, last = 0, owed = 0, frames = 0, paused = false, offscreen = false;
  const held = new Set();   // sources holding a button, e.g. "key:ArrowUp" or "pad:up"
  const bits = new Map();   // source -> button bit

  const say = (text) => { status.textContent = text; };
  const state = (s) => { el.dataset.state = s; };

  // Whole-number scaling, so every N64 pixel is the same size on screen.
  function fit() {
    const room = el.clientWidth;
    // As large as fits the column, and small enough to keep the buttons below it on screen.
    const k = Math.min(3, Math.floor(room / 320), Math.max(1, Math.floor((innerHeight - 220) / 240)));
    screen.style.width = (k >= 1 ? 320 * k : room) + "px";
  }
  fit();
  addEventListener("resize", fit);

  function fail(text) {
    stop();
    state("error");
    overlay.hidden = false;
    startBtn.hidden = true;
    message.textContent = text;
    pauseBtn.disabled = resetBtn.disabled = true;
    say("");
  }

  function pressed() {
    let mask = 0;
    for (const source of held) mask |= bits.get(source) || 0;
    for (const pad of navigator.getGamepads ? navigator.getGamepads() : []) {
      if (!pad || !pad.connected) continue;
      const b = (i) => pad.buttons[i] && pad.buttons[i].pressed;
      const y = pad.axes[1] || 0, x = pad.axes[0] || 0;
      if (b(12) || y < -0.5) mask |= core.BUTTON.UP;
      if (b(13) || y > 0.5) mask |= core.BUTTON.DOWN;
      if (b(14) || x < -0.5) mask |= core.BUTTON.LEFT;
      if (b(15) || x > 0.5) mask |= core.BUTTON.RIGHT;
      if (b(0)) mask |= core.BUTTON.A;
      if (b(1)) mask |= core.BUTTON.B;
      if (b(9)) mask |= core.BUTTON.START;
    }
    return mask;
  }

  function tick(now) {
    raf = requestAnimationFrame(tick);
    owed += Math.min(now - last, 100);
    last = now;
    let ran = 0;
    while (owed >= FRAME_MS - 1 && ran < 3) {
      machine.setButtons(pressed());
      if (!machine.runFrame()) return fail("The emulator stopped: " + machine.error());
      owed -= FRAME_MS;
      ran++;
    }
    if (owed > FRAME_MS) owed = 0;
    if (ran && machine.draw(image.data)) {
      ctx.putImageData(image, 0, 0);
      frames += ran;
      el.dataset.frames = frames;
    }
  }

  function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; }
  function go() {
    if (raf || !machine || paused || offscreen || document.hidden) return;
    last = performance.now();
    owed = 0;
    raf = requestAnimationFrame(tick);
  }
  function setPaused(p) {
    paused = p;
    pauseBtn.textContent = p ? "Resume" : "Pause";
    pauseBtn.setAttribute("aria-pressed", String(p));
    state(p ? "paused" : "running");
    say(p ? "Paused." : "Running. Hold Arrow Up or Arrow Down to move the left paddle.");
    if (p) stop(); else go();
  }
  function power() {
    stop();
    machine = core.boot(rom);
    frames = 0;
    held.clear();
    setPaused(false);
  }

  async function start() {
    startBtn.disabled = true;
    state("loading");
    message.textContent = "Loading the emulator and the ROM…";
    try {
      ctx = canvas.getContext("2d", { alpha: false });
      if (!ctx) throw new Error("no 2D canvas");
      const [mod, res] = await Promise.all([import(new URL("n64js-core.js", base).href), fetch(new URL("pong.z64", base))]);
      if (!res.ok) throw new Error("pong.z64: HTTP " + res.status);
      core = mod;
      rom = await res.arrayBuffer();
      image = ctx.createImageData(core.WIDTH, core.HEIGHT);
      power();
    } catch (e) {
      return fail("The game could not start in this browser (" + (e && e.message || e) + "). The screenshots above show what it looks like.");
    }
    overlay.hidden = true;
    pauseBtn.disabled = resetBtn.disabled = false;
    for (const b of el.querySelectorAll(".hold")) b.disabled = false;
    canvas.focus({ preventScroll: true });
  }
  startBtn.addEventListener("click", start);
  pauseBtn.addEventListener("click", () => { setPaused(!paused); canvas.focus({ preventScroll: true }); });
  resetBtn.addEventListener("click", () => { power(); canvas.focus({ preventScroll: true }); });

  // Keyboard: only while the game canvas has the focus, so the page scrolls as usual otherwise.
  const KEYS = { ArrowUp: "UP", KeyW: "UP", ArrowDown: "DOWN", KeyS: "DOWN", ArrowLeft: "LEFT", KeyA: "LEFT", ArrowRight: "RIGHT", KeyD: "RIGHT", KeyX: "A", KeyZ: "B", Enter: "START" };
  canvas.addEventListener("keydown", (e) => {
    if (!machine || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === "KeyP") { setPaused(!paused); e.preventDefault(); return; }
    const name = KEYS[e.code];
    if (e.code === "Space") e.preventDefault();   // would scroll the page
    if (!name) return;
    e.preventDefault();
    bits.set("key:" + e.code, core.BUTTON[name]);
    held.add("key:" + e.code);
  });
  canvas.addEventListener("keyup", (e) => { held.delete("key:" + e.code); });
  canvas.addEventListener("blur", () => { for (const s of [...held]) if (s.startsWith("key:")) held.delete(s); });

  // On-screen buttons: held with a finger, the mouse, or Space/Enter.
  for (const b of el.querySelectorAll(".hold")) {
    const source = "pad:" + b.dataset.button;
    const down = () => { if (!machine) return; bits.set(source, core.BUTTON[b.dataset.button]); held.add(source); b.classList.add("down"); };
    const up = () => { held.delete(source); b.classList.remove("down"); };
    b.addEventListener("pointerdown", (e) => { e.preventDefault(); try { b.setPointerCapture(e.pointerId); } catch {} down(); });
    for (const t of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) b.addEventListener(t, up);
    b.addEventListener("keydown", (e) => { if (e.code === "Space" || e.code === "Enter") { e.preventDefault(); down(); } });
    b.addEventListener("keyup", (e) => { if (e.code === "Space" || e.code === "Enter") up(); });
    b.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  // Do not burn the battery when nobody can see the game.
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); else go(); });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => { offscreen = !entries[0].isIntersecting; if (offscreen) stop(); else go(); }).observe(screen);
  }
  state("idle");
}

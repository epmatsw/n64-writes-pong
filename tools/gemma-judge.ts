// gemma-judge.ts: is a generated program actually the game? Deterministic: each program is linked
// with tools/game-host/fixtime.c (time() returns GAME_TIME) and judged under TIMES fixed values
// (1..5); each check and the verdict are the majority over those runs (nPass and passAll are also
// reported).
// It runs a generated program on the host (tools/game-host/game.h, under
// ASan/UBSan) with scripted controllers and judges the draw calls, without reading the source:
//   snake: something advances a fixed step per tick with no input (moves); a bot that steers the head
//          towards the food makes it go both horizontally and vertically (turns); the number of
//          rects or a displayed number then goes up (eats); left alone it stops, restarts or shows
//          GAME OVER (dies).
//   pong:  a small rect travels on its own (ball) and changes vertical or horizontal direction
//          (bounces); a tall rect goes up with UP held and down with DOWN held (paddle); another
//          tall rect moves by itself (ai); a displayed number goes up (scores); a player who keeps
//          the paddle level with the ball sends it back, and does so more often than a paddle
//          parked at the top (returns).
// usage: bun tools/gemma-judge.ts snake|pong FILE.c [...]     prints one JSON line per file
// As a module: judge(task, file) -> { compiles, runs, checks..., pass, nPass, passAll }
import { join, resolve } from "node:path";
const root = resolve(import.meta.dir, "..");
type Rect = { x: number; y: number; w: number; h: number; c: number };
type Frame = { held: number; rects: Rect[]; nums: number[]; texts: string[] };
function parse(t: string): Frame[] {
  const fs: Frame[] = [];
  for (const l of t.split("\n")) {
    const p = l.split(" ");
    if (p[0] === "F") fs.push({ held: +p[2], rects: [], nums: [], texts: [] });
    else if (!fs.length) continue;
    else if (p[0] === "R") fs[fs.length - 1].rects.push({ x: +p[1], y: +p[2], w: +p[3], h: +p[4], c: +p[5] });
    else if (p[0] === "N") fs[fs.length - 1].nums.push(+p[3]);
    else if (p[0] === "T") fs[fs.length - 1].texts.push(p.slice(3).join(" "));
  }
  return fs.slice(0, -1); // the last frame was not drawn
}
async function run(exe: string, policy: string, dir: string, time: number): Promise<Frame[] | null> {
  const tr = join(dir, `trace-${policy}-${process.pid}-${Math.random().toString(36).slice(2)}.txt`);
  const p = await Bun.$`${exe}`.env({ ...process.env, GAME_POLICY: policy, GAME_TRACE: tr, GAME_TIME: String(time) }).nothrow().quiet();
  const f = Bun.file(tr); const t = (await f.exists()) ? await f.text() : "";
  await Bun.$`rm -f ${tr}`.nothrow().quiet();
  return p.exitCode === 0 ? parse(t) : null;
}
const small = (r: Rect) => r.w <= 16 && r.h <= 16 && r.w > 0 && r.h > 0;
const numsUp = (fs: Frame[]) => { let ups = 0; for (let i = 1; i < fs.length; i++) for (let j = 0; j < fs[i].nums.length; j++) if (fs[i - 1].nums[j] !== undefined && fs[i].nums[j] > fs[i - 1].nums[j]) ups++; return ups; };
// the new small rect of each frame (the snake's head), or null
function heads(fs: Frame[]) {
  return fs.map((f, i) => { if (!i) return null; const prev = new Set(fs[i - 1].rects.map(r => r.x + "," + r.y)); return f.rects.find(r => small(r) && !prev.has(r.x + "," + r.y)) ?? null; });
}
function judgeSnake(none: Frame[], bot: Frame[]) {
  const h = heads(none).slice(0, 60);
  const steps: number[] = [];
  for (let i = 2; i < h.length; i++) if (h[i] && h[i - 1]) steps.push(Math.abs(h[i]!.x - h[i - 1]!.x) + Math.abs(h[i]!.y - h[i - 1]!.y));
  const mode = steps.sort((a, b) => a - b)[steps.length >> 1] ?? 0;
  const moves = steps.length >= 8 && mode >= 2 && steps.filter(s => s === mode).length >= steps.length * 0.7;
  const hb = heads(bot); let horiz = 0, vert = 0;
  for (let i = 2; i < hb.length; i++) if (hb[i] && hb[i - 1]) { if (hb[i]!.x !== hb[i - 1]!.x && hb[i]!.y === hb[i - 1]!.y) horiz++; if (hb[i]!.y !== hb[i - 1]!.y && hb[i]!.x === hb[i - 1]!.x) vert++; }
  const turns = horiz >= 3 && vert >= 3;
  const count = (f: Frame) => f.rects.filter(small).length;
  let grew = 0; for (let i = 1; i < bot.length; i++) if (count(bot[i]) === count(bot[i - 1]) + 1) grew++;
  const eats = grew >= 2 || numsUp(bot) >= 2;
  // left alone: after frame 300 nothing new appears, or GAME OVER was shown, or the head jumped back (restart)
  const late = heads(none).slice(300, 600).filter(Boolean).length;
  const over = none.some(f => f.texts.some(t => /over|dead|lose|lost/i.test(t)));
  const dies = moves && (late < 30 || over);
  return { moves, turns, eats, dies, pass: moves && turns && eats && dies };
}
// how often the ball turns back near the left edge (a return off the player's paddle, if there is one)
function leftTurns(fs: Frame[], n: number) {
  let best = 0;
  for (let i = 0; i < n; i++) {
    const t = fs.map(f => f.rects[i]).filter(Boolean); if (t.length < 100 || !small(t[0])) continue;
    let turns = 0, pdx = 0;
    for (let k = 1; k < t.length; k++) { const dx = t[k].x - t[k - 1].x; if (Math.abs(dx) >= 40) { pdx = 0; continue; } if (dx > 0 && pdx < 0 && t[k].x < 64) turns++; if (dx) pdx = dx; }
    best = Math.max(best, turns);
  }
  return best;
}
function judgePong(none: Frame[], up: Frame[], down: Frame[], bot: Frame[]) {
  const n = Math.min(...none.slice(0, 600).map(f => f.rects.length));
  const track = (fs: Frame[], i: number) => fs.map(f => f.rects[i]).filter(Boolean);
  let ball = false, bounces = false, paddle = false, ai = false;
  for (let i = 0; i < n; i++) {
    const t = track(none, i); if (t.length < 100) continue;
    const r = t[0];
    if (small(r)) {
      let xm = 0, ys = 0, xs = 0, pdy = 0, pdx = 0;
      for (let k = 1; k < t.length; k++) { const dx = t[k].x - t[k - 1].x, dy = t[k].y - t[k - 1].y; if (dx) xm++; if (dy && pdy && Math.sign(dy) !== Math.sign(pdy) && Math.abs(dy) < 40) ys++; if (dx && pdx && Math.sign(dx) !== Math.sign(pdx) && Math.abs(dx) < 40) xs++; if (dy) pdy = dy; if (dx) pdx = dx; }
      if (xm >= t.length * 0.6) { ball = true; if (ys + xs >= 1) bounces = true; }
    } else if (r.h >= 2 * r.w && r.h < 200) {
      const tu = track(up, i), td = track(down, i);
      if (tu.length > 40 && td.length > 40) {
        const du = Math.min(...tu.slice(0, 60).map(q => q.y)) - tu[0].y, dd = Math.max(...td.slice(0, 60).map(q => q.y)) - td[0].y;
        const selfMoves = new Set(t.slice(0, 300).map(q => q.y)).size > 3;
        if (du < -4 && dd > 4 && !selfMoves) paddle = true; else if (selfMoves) ai = true;
      }
    }
  }
  const scores = numsUp(none) + numsUp(up) >= 2;
  // the paddle must matter: a player who follows the ball returns it at least twice, and more often than one parked at the top
  const withBot = leftTurns(bot, n), parked = leftTurns(up, n);
  const returns = withBot >= 2 && withBot > parked;
  return { ball, bounces, paddle, ai, scores, returns, pass: ball && bounces && paddle && scores && returns };
}
export const TIMES = [1, 2, 3, 4, 5];
export async function judge(task: string, file: string) {
  const dir = resolve(file, ".."), exe = file.replace(/\.c$/, ".host");
  const cc = await Bun.$`clang -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -Werror=implicit-function-declaration -w -I${join(root, "tools/game-host")} -o ${exe} ${file} ${join(root, "tools/game-host/fixtime.c")}`.nothrow().quiet();
  if (cc.exitCode !== 0) return { compiles: false, runs: false, pass: false, nPass: 0, passAll: false };
  const pols = task === "snake" ? ["none", "snakebot"] : ["none", "up", "down", "pongbot"];
  const per: any[] = [];
  for (const time of TIMES) {
    const tr = await Promise.all(pols.map(p => run(exe, p, dir, time)));
    if (tr.some(t => !t || t.length < 100)) per.push({ compiles: true, runs: false, pass: false });
    else per.push({ compiles: true, runs: true, ...(task === "snake" ? judgeSnake(tr[0]!, tr[1]!) : judgePong(tr[0]!, tr[1]!, tr[2]!, tr[3]!)) });
  }
  const maj = (k: string) => per.filter(r => r[k]).length * 2 > per.length;
  const r: any = {};
  for (const k of Object.keys(per[0])) r[k] = maj(k);
  r.nPass = per.filter(x => x.pass).length; r.passAll = r.nPass === per.length;
  return r;
}
if (import.meta.main) {
  const [task, ...files] = Bun.argv.slice(2);
  for (const f of files) console.log(JSON.stringify({ file: f.split("/").slice(-2).join("/"), ...(await judge(task, resolve(f))) }));
}
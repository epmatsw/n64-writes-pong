// gemma-decode.ts: the text of a llmgemma.z64 run from its log (the "[gm] resumed ids" and
// "[gm] tok STEP ID ..." lines, so a run resumed from a checkpoint is decoded whole), with the token
// pieces of the exported file (tools/gemma-export.ts).
//
//   bun tools/gemma-decode.ts GEMMA.bin LOG [LOG...] [--ids] [--c]
//   LOG may also be the ROM's output file (gemma-out.txt, from the SD card): its token ids are used
//   --ids prints the ids instead; --c prints the C program: '#include "game.h"' (the prompt's
//   last line) + the text up to the closing code fence
import { openSync, readSync, readFileSync } from "node:fs";

const args = Bun.argv.slice(2);
const flags = new Set(args.filter(a => a.startsWith("--")));
const [bin, ...logs] = args.filter(a => !a.startsWith("--"));
const fd = openSync(bin, "r");
const rd = (off: number, n: number) => { const b = Buffer.alloc(n); readSync(fd, b, 0, n, off); return b; };
const h = rd(0, 256), w = (i: number) => h.readUInt32BE(4 * i);
const E = w(12), offIds = w(21), offStrs = w(22), strsBytes = w(23);
const idb = rd(offIds, 4 * E), sb = rd(offStrs, strsBytes);
const piece = new Map<number, Buffer>();
for (let i = 0, o = 0; i < E; i++) { const n = sb[o++]; piece.set(idb.readUInt32BE(4 * i), sb.subarray(o, o + n)); o += n; }
const ids: number[] = [];
for (const log of logs) for (const [li, l] of readFileSync(log, "latin1").split("\n").entries()) {
  // the ROM's output file (sd:/n64-llm/gemma-out.txt): its token-id line follows "=== token ids (N) ==="
  if (/^=== token ids \(\d+\) ===$/.test(l)) { const nx = readFileSync(log, "latin1").split("\n")[li + 1].trim(); if (nx) ids.push(...nx.split(",").map(Number)); continue; }
  let m = /\[gm\] resumed ids ([\d,]+)/.exec(l);
  if (m) { ids.push(...m[1].split(",").map(Number)); continue; }
  m = /^\[gm\] tok (\d+) (\d+) /.exec(l.trim());
  if (m) { const s = Number(m[1]); ids[s] = Number(m[2]); }
}
if (flags.has("--ids")) { console.log(ids.join(",")); process.exit(0); }
let text = Buffer.concat(ids.map(id => piece.get(id) ?? Buffer.alloc(0))).toString("utf8");
if (flags.has("--c")) { const k = text.indexOf("```"); text = '#include "game.h"\n' + (k >= 0 ? text.slice(0, k) : text); }
process.stdout.write(text);

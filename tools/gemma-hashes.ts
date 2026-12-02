// gemma-hashes.ts: the divergence alarm's table (rom:/hashes.bin) from a host replay's stderr (GM_LOGHASH=1:
// "phash POS HASH" per prompt pass, "lhash N HASH" per token) or from the text form of such a file.
//   bun tools/gemma-hashes.ts REPLAY.err OUT.bin --np 794 --ctx 2112 --seed 10 --batch 12 [--text OUT.txt] [--flip-token N | --flip-pass N]
// big-endian words: "GMH1", prompt tokens, cache positions, seed, prompt passes, tokens, batch, 0, then the hashes.
const a = Bun.argv.slice(2), opt = (k: string) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : undefined; };
const lines = (await Bun.file(a[0]).text()).split("\n"), P: number[] = [], T: number[] = [], batch = Number(opt("--batch"));
for (const l of lines) {
  let m = /^phash (\d+) ([0-9a-f]{8})$/.exec(l);
  if (m) { if (Number(m[1]) !== P.length * batch) throw new Error("prompt pass at " + m[1] + ", expected " + P.length * batch); P.push(parseInt(m[2], 16)); continue; }
  m = /^lhash (\d+) ([0-9a-f]{8})$/.exec(l);
  if (m) { if (Number(m[1]) !== T.length) throw new Error("token hash " + m[1] + " out of order"); T.push(parseInt(m[2], 16)); }
}
if (!P.length || !T.length) throw new Error("no hashes in " + a[0]);
if (opt("--text")) await Bun.write(opt("--text")!, P.map((h, i) => "phash " + i * batch + " " + h.toString(16).padStart(8, "0")).concat(T.map((h, i) => "lhash " + i + " " + h.toString(16).padStart(8, "0"))).join("\n") + "\n");
if (opt("--flip-token")) T[Number(opt("--flip-token"))] ^= 1;
if (opt("--flip-pass")) P[Number(opt("--flip-pass"))] ^= 1;
const w = [0x474d4831, Number(opt("--np")), Number(opt("--ctx")), Number(opt("--seed")), P.length, T.length, batch, 0, ...P, ...T];
const b = Buffer.alloc(w.length * 4); w.forEach((v, i) => b.writeUInt32BE(v >>> 0, 4 * i));
await Bun.write(a[1], b);
console.log(a[1] + ": " + P.length + " prompt passes, " + T.length + " tokens, " + b.length + " bytes");

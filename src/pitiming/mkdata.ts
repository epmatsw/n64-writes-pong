// Writes the pitiming test data: word i (big-endian u32 at byte 4*i) is expect(i), which
// src/pitiming/main.c recomputes on the console, so no checksum is stored.
// usage: bun mkdata.ts [--soak] SIZE_MB OUT (--soak: pisoak's data, soak_word in pidata.h)
export const PAT_WORDS = 1 << 18; // the first 1 MB holds worst-case bus patterns

function hash32(x: number): number {
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x85ebca6b) >>> 0;
  x = (x ^ (x >>> 13)) >>> 0;
  x = Math.imul(x, 0xc2b2ae35) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

export function expect(i: number): number {
  if (i < PAT_WORDS) {
    const b = 1 << (i & 15);
    switch ((i >>> 10) & 7) { // 4 KB blocks
      case 0: return 0xffffffff;
      case 1: return 0;
      case 2: return 0xaaaaaaaa;
      case 3: return 0x55555555;
      case 4: return i & 1 ? 0 : 0xffffffff; // FFFF FFFF 0000 0000 ...
      case 5: return 0xffff0000; // every 16-bit bus read flips all lines
      case 6: return 0xaaaa5555; // every line flips on every read
      default: return ((b << 16) | (~b & 0xffff)) >>> 0; // walking one / walking zero
    }
  }
  return hash32((Math.imul(i, 0x9e3779b9) + 0x7f4a7c15) >>> 0);
}

// pisoak's data (pidata.h soak_word): the same patterns, then a Weyl sequence through an xorshift mix.
function soakMix(x: number): number {
  x = (x ^ (x >>> 15)) >>> 0;
  x = (x ^ (x << 7)) >>> 0;
  return (x ^ (x >>> 11)) >>> 0;
}
export function soakWord(i: number): number {
  return i < PAT_WORDS ? expect(i) : soakMix((Math.imul(i, 0x9e3779b1) + 0x7f4a7c15) >>> 0);
}

if (import.meta.main) {
  const args = Bun.argv.slice(2);
  const soak = args[0] === "--soak";
  if (soak) args.shift();
  const [mb, out] = [Number(args[0]), args[1]];
  if (!(mb > 0) || !out) throw new Error("usage: bun mkdata.ts [--soak] SIZE_MB OUT");
  const n = mb << 18;
  const buf = new Uint8Array(n * 4);
  const dv = new DataView(buf.buffer);
  const f = soak ? soakWord : expect;
  for (let i = 0; i < n; i++) dv.setUint32(i * 4, f(i), false);
  await Bun.write(out, buf);
}

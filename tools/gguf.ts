// gguf.ts: a small GGUF reader (header, metadata, tensor table; tensor data read on demand).
// Used by tools/gemma-export.ts. Types handled for data: F32, F16, BF16, Q8_0.
import { openSync, readSync, closeSync } from "node:fs";

export type GTensor = { name: string; dims: number[]; n: number; type: number; offset: number; bytes: number };
export const GT = { F32: 0, F16: 1, Q8_0: 8, BF16: 30 } as const;
const TYPE_SIZE: Record<number, [number, number]> = { 0: [1, 4], 1: [1, 2], 8: [32, 34], 30: [1, 2] }; // [block elems, block bytes]

export class GGUF {
  fd: number; kv: Record<string, any> = {}; tensors = new Map<string, GTensor>(); dataStart = 0;
  constructor(public path: string) {
    this.fd = openSync(path, "r");
    let buf = Buffer.alloc(32 << 20); readSync(this.fd, buf, 0, buf.length, 0);
    let off = 0;
    const u32 = () => { const v = buf.readUInt32LE(off); off += 4; return v; };
    const u64 = () => { const v = Number(buf.readBigUInt64LE(off)); off += 8; return v; };
    const str = () => { const n = u64(); const s = buf.toString("utf8", off, off + n); off += n; return s; };
    const val = (t: number): any => {
      switch (t) {
        case 0: return buf.readUInt8(off++); case 1: return buf.readInt8(off++);
        case 2: { const v = buf.readUInt16LE(off); off += 2; return v; } case 3: { const v = buf.readInt16LE(off); off += 2; return v; }
        case 4: return u32(); case 5: { const v = buf.readInt32LE(off); off += 4; return v; }
        case 6: { const v = buf.readFloatLE(off); off += 4; return v; } case 7: return buf.readUInt8(off++) !== 0;
        case 8: return str(); case 10: return u64(); case 11: { const v = Number(buf.readBigInt64LE(off)); off += 8; return v; }
        case 12: { const v = buf.readDoubleLE(off); off += 8; return v; }
        case 9: { const et = u32(), n = u64(); const a: any[] = new Array(n); for (let i = 0; i < n; i++) a[i] = val(et); return a; }
      }
      throw new Error("gguf: value type " + t);
    };
    if (buf.toString("ascii", 0, 4) !== "GGUF") throw new Error(path + ": not GGUF");
    off = 4; u32(); const nT = u64(), nKV = u64();
    for (let i = 0; i < nKV; i++) { const k = str(), t = u32(); this.kv[k] = val(t); }
    const list: GTensor[] = [];
    for (let i = 0; i < nT; i++) {
      const name = str(), nd = u32(); const dims: number[] = []; for (let d = 0; d < nd; d++) dims.push(u64());
      const type = u32(), offset = u64(), n = dims.reduce((a, b) => a * b, 1);
      const ts = TYPE_SIZE[type]; const bytes = ts ? n / ts[0] * ts[1] : -1;
      list.push({ name, dims, n, type, offset, bytes });
    }
    const align = this.kv["general.alignment"] ?? 32;
    this.dataStart = Math.ceil(off / align) * align;
    for (const t of list) this.tensors.set(t.name, t);
  }
  t(name: string) { const t = this.tensors.get(name); if (!t) throw new Error("gguf: no tensor " + name); return t; }
  has(name: string) { return this.tensors.has(name); }
  raw(t: GTensor, from = 0, len = t.bytes): Buffer {
    const b = Buffer.alloc(len); let got = 0;
    while (got < len) { const k = readSync(this.fd, b, got, Math.min(len - got, 1 << 30), this.dataStart + t.offset + from + got); if (k <= 0) throw new Error("short read"); got += k; }
    return b;
  }
  // rows [r0, r0+nr) of a 2-D tensor (dims[0] = row length) as float32
  rowsF32(name: string, r0 = 0, nr?: number): Float32Array {
    const t = this.t(name), n = t.dims[0], rows = nr ?? (t.n / n - r0);
    const [be, bb] = TYPE_SIZE[t.type] ?? [0, 0];
    if (!be) throw new Error("gguf: unsupported type " + t.type + " for " + name);
    const rowBytes = n / be * bb, b = this.raw(t, r0 * rowBytes, rows * rowBytes), out = new Float32Array(rows * n);
    if (t.type === GT.F32) { for (let i = 0; i < out.length; i++) out[i] = b.readFloatLE(4 * i); }
    else if (t.type === GT.F16) { for (let i = 0; i < out.length; i++) out[i] = f16(b.readUInt16LE(2 * i)); }
    else if (t.type === GT.BF16) { const u = new Uint32Array(1), f = new Float32Array(u.buffer); for (let i = 0; i < out.length; i++) { u[0] = b.readUInt16LE(2 * i) << 16; out[i] = f[0]; } }
    else if (t.type === GT.Q8_0) { for (let blk = 0; blk < out.length / 32; blk++) { const d = f16(b.readUInt16LE(34 * blk)); for (let j = 0; j < 32; j++) out[32 * blk + j] = d * b.readInt8(34 * blk + 2 + j); } }
    return out;
  }
  // Q8_0 rows as raw (int8 values, f16 scale bits) without any rounding
  rowsQ8(name: string, r0: number, nr: number): { q: Int8Array; d: Uint16Array } {
    const t = this.t(name), n = t.dims[0];
    if (t.type !== GT.Q8_0) throw new Error(name + " is not Q8_0");
    const rowBytes = n / 32 * 34, b = this.raw(t, r0 * rowBytes, nr * rowBytes), nb = nr * n / 32;
    const q = new Int8Array(nr * n), d = new Uint16Array(nb);
    for (let blk = 0; blk < nb; blk++) { d[blk] = b.readUInt16LE(34 * blk); for (let j = 0; j < 32; j++) q[32 * blk + j] = b.readInt8(34 * blk + 2 + j); }
    return { q, d };
  }
  close() { closeSync(this.fd); }
}

const f16buf = new Float32Array(1);
export function f16(h: number): number {
  const s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  let v: number;
  if (e === 0) v = m * 2 ** -24; else if (e === 31) v = m ? NaN : Infinity; else v = (1 + m / 1024) * 2 ** (e - 15);
  f16buf[0] = s ? -v : v; return f16buf[0];
}
// float -> f16 bits, round to nearest even (as ggml's GGML_FP32_TO_FP16 on hardware with F16C/NEON)
const cvt = new Float32Array(1), cvu = new Uint32Array(cvt.buffer);
export function toF16(x: number): number {
  cvt[0] = x; const u = cvu[0], s = (u >>> 16) & 0x8000; let e = ((u >>> 23) & 255) - 127 + 15, m = u & 0x7fffff;
  if (((u >>> 23) & 255) === 255) return s | 0x7c00 | (m ? 0x200 : 0);
  if (e >= 31) return s | 0x7c00;
  if (e <= 0) { if (e < -10) return s; m |= 0x800000; const sh = 14 - e; let r = m >> sh; const rem = m & ((1 << sh) - 1), half = 1 << (sh - 1); if (rem > half || (rem === half && (r & 1))) r++; return s | r; }
  let r = (e << 10) | (m >> 13); const rem = m & 0x1fff; if (rem > 0x1000 || (rem === 0x1000 && (r & 1))) r++; return s | r;
}

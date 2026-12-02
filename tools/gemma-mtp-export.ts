// gemma-mtp-export.ts: Gemma-4-E2B's MTP drafter (mtp-gemma-4-E2B-it.gguf, llama.cpp arch
// "gemma4-assistant") -> the file the engine reads next to gemma.bin (src/llm/gemma.c, docs/engine.md).
//
// usage: bun tools/gemma-mtp-export.ts MTP.gguf OUT.bin [--vocab tools/gemma4-vocab.json] [--stage 49152]
//
// The drafter (llama.cpp src/models/gemma4-assistant.cpp): x = pre_proj [embd(t) * sqrt(1536), h]
// (the big model's token embedding and its last post-norm hidden state h), 4 layers of width 256
// with no K/V projections of their own (layers 0-2 attend over the big model's layer-13 cache,
// layer 3 over layer 14's), then logits = token_embd_256 @ rmsnorm(x) * output_norm and the next
// hidden state h' = post_proj @ that same vector. Its output head is cut to the same token set,
// in the same order, as gemma.bin's.
//
// Layout, big-endian, every section 512-byte aligned:
//   header (4 KB): config words; a layer table at word 64 (8 words per layer), a tensor directory
//     at word 128 (8 words per tensor, the order a draft step reads them)
//   norms: per layer attn_norm, q_norm (hd), post_attention_norm, ffn_norm, post_ffw_norm,
//     out_scale (+3 pad) as f32; then output_norm
//   stream: tensors as in gemma.bin (units of R rows: blocked int8 weights, then f16 scales)
import { GGUF } from "./gguf.ts";
import { openSync, writeSync, closeSync, readFileSync } from "node:fs";

const args = Bun.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const [model, outPath] = args;
if (!model || !outPath) { console.error("usage: bun tools/gemma-mtp-export.ts MTP.gguf OUT.bin [--vocab V.json]"); process.exit(1); }
const g = new GGUF(model);
const A = "gemma4-assistant.";
const kv = (k: string) => g.kv[A + k];
if (g.kv["general.architecture"] !== "gemma4-assistant") throw new Error("not a gemma4-assistant GGUF");
const dim: number = kv("embedding_length"), L: number = kv("block_count"), dimT: number = kv("embedding_length_out");
const nHead: number = kv("attention.head_count"), hdFull: number = kv("attention.key_length"), hdSwa: number = kv("attention.key_length_swa");
const ff: number = kv("feed_forward_length"), swaPat: boolean[] = kv("attention.sliding_window_pattern");
const eps: number = kv("attention.layer_norm_rms_epsilon");
const GS = 32, STAGE = Number(opt("--stage", "49152"));
const ropeFreqs = g.rowsF32("rope_freqs.weight");
const rotPairsFull = ropeFreqs.findIndex(v => v !== 1);
for (let i = rotPairsFull; i < ropeFreqs.length; i++) if (ropeFreqs[i] < 1e29) throw new Error("rope_freqs: expected 1 then 1e30");

const vocab: number[] = (JSON.parse(readFileSync(opt("--vocab", "tools/gemma4-vocab.json")!, "utf8")).ids as number[]).slice().sort((a, b) => a - b);
const V = vocab.length, Vp = (V + 7) & ~7;

const fd = openSync(outPath, "w");
let pos = 0;
const put = (b: Buffer | Uint8Array) => { writeSync(fd, b, 0, b.length, pos); pos += b.length; };
const align = (a: number) => { const p = Math.ceil(pos / a) * a; if (p > pos) put(Buffer.alloc(p - pos)); };
const f32be = (a: ArrayLike<number>) => { const b = Buffer.alloc(4 * a.length); for (let i = 0; i < a.length; i++) b.writeFloatBE(a[i], 4 * i); return b; };
const fbits = (x: number) => { const b = Buffer.alloc(4); b.writeFloatBE(x); return b.readUInt32BE(); };

type Dir = { kind: number; layer: number; off: number; n: number; d: number; R: number };
const dir: Dir[] = [];
function streamTensor(kind: number, layer: number, name: string, srcRows: number[] | null, d: number) {
  const t = g.t(name), n = t.dims[0], G = n / GS;
  if (t.type !== 8) throw new Error(name + ": expected Q8_0");
  const R = Math.max(8, Math.min(Math.floor(STAGE / n / 8) * 8, Math.floor(65536 / (G * 32)) * 8));
  dir.push({ kind, layer, off: pos, n, d, R });
  for (let u0 = 0; u0 < d; u0 += R) {
    const rows = Math.min(R, d - u0);
    let q: Int8Array, s: Uint16Array;
    if (srcRows) {
      q = new Int8Array(rows * n); s = new Uint16Array(rows * G);
      for (let r = 0; r < rows; r++) { const src = srcRows[u0 + r]; if (src < 0) continue; const w = g.rowsQ8(name, src, 1); q.set(w.q, r * n); s.set(w.d, r * G); }
    } else ({ q, d: s } = g.rowsQ8(name, u0, rows));
    const wb = Buffer.alloc(rows * n);
    for (let b = 0; b < rows / 8; b++) for (let gi = 0; gi < G; gi++) for (let k = 0; k < GS; k++) {
      const o = ((b * G + gi) * GS + k) * 8, src = (b * 8) * n + gi * GS + k;
      for (let r = 0; r < 8; r++) wb[o + r] = q[src + r * n] & 255;
    }
    const sb = Buffer.alloc(rows * G * 2);
    for (let i = 0; i < rows * G; i++) sb.writeUInt16BE(s[i], 2 * i);
    put(wb); put(sb); align(16);
  }
  align(512);
}

put(Buffer.alloc(4096));
const offNorms = pos, normOffs: number[] = [];
for (let l = 0; l < L; l++) {
  const P = "blk." + l + ".";
  normOffs.push(pos);
  put(f32be(g.rowsF32(P + "attn_norm.weight")));
  put(f32be(g.rowsF32(P + "attn_q_norm.weight")));
  for (const nm of ["post_attention_norm", "ffn_norm", "post_ffw_norm"]) put(f32be(g.rowsF32(P + nm + ".weight")));
  put(f32be([g.rowsF32(P + "layer_output_scale.weight")[0], 0, 0, 0]));
}
const offOutNorm = pos; put(f32be(g.rowsF32("output_norm.weight")));
const normsBytes = pos - offNorms; align(512);

const offStream = pos, layerTab: number[][] = [];
streamTensor(16, -1, "nextn.pre_projection.weight", null, dim);
for (let l = 0; l < L; l++) {
  const P = "blk." + l + ".", hd = swaPat[l] ? hdSwa : hdFull, first = dir.length;
  streamTensor(0, l, P + "attn_q.weight", null, nHead * hd);
  streamTensor(3, l, P + "attn_output.weight", null, dim);
  streamTensor(4, l, P + "ffn_gate.weight", null, ff);
  streamTensor(5, l, P + "ffn_up.weight", null, ff);
  streamTensor(6, l, P + "ffn_down.weight", null, dim);
  layerTab.push([swaPat[l] ? 0 : 1, hd, normOffs[l], first, dir.length - first, 0, 0, 0]);
}
streamTensor(15, -1, "token_embd.weight", Array.from({ length: Vp }, (_, i) => i < V ? vocab[i] : -1), Vp);
streamTensor(17, -1, "nextn.post_projection.weight", null, dimT);
const streamBytes = pos - offStream;
align(512);
const total = pos;

const H = Buffer.alloc(4096);
const words = [0x474d5450, 1, dim, L, nHead, hdSwa, hdFull, ff, dimT, V, Vp, GS, STAGE, dir.length, total,
  offNorms, normsBytes, offOutNorm, offStream, streamBytes, fbits(kv("rope.freq_base_swa")), fbits(kv("rope.freq_base")), rotPairsFull, fbits(eps)];
words.forEach((w, i) => H.writeUInt32BE(w >>> 0, 4 * i));
layerTab.forEach((t, l) => t.forEach((w, i) => H.writeUInt32BE(w >>> 0, 4 * (64 + 8 * l + i))));
if (128 + 8 * dir.length > 1024) throw new Error("directory too large");
dir.forEach((t, i) => [t.kind, t.layer, t.off, t.n, t.d, t.R, 0, 0].forEach((w, j) => H.writeUInt32BE(w >>> 0, 4 * (128 + 8 * i + j))));
writeSync(fd, H, 0, H.length, 0);
closeSync(fd);
console.log(outPath + ": drafter " + L + " layers x " + dim + ", head " + V + " rows, " + dir.length + " tensors, " + (streamBytes / 1048576).toFixed(2) + " MB per draft step, total " + (total / 1048576).toFixed(2) + " MB");

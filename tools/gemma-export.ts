// gemma-export.ts: Gemma-4-E2B GGUF (Q8_0) -> the N64 engine's file (src/llm/gemma.c, docs/engine.md).
//
// usage: bun tools/gemma-export.ts MODEL.gguf OUT.bin [--vocab tools/gemma4-vocab.json]
//          [--prompts PROMPTS.json] [--layers N] [--stage 49152]
//
// The vocabulary is cut: the output head keeps the rows of the --vocab set (local ids 0..V-1, in
// id order); the token table also has rows for every token of --prompts that is not in the set
// (local ids V..E-1). Every Q8_0 tensor keeps its int8 values and f16 scales exactly (group size
// 32). The F32 tensors (inp_gate, proj) are quantized the way ggml's q8_0 reference does it. The
// per-layer input of a token (docs/engine.md step 2) is computed here in float and stored per
// token, so per_layer_model_proj never reaches the N64.
//
// File layout, big-endian (the N64's order), every section 512-byte aligned:
//   header (64 KB): 64 config words, a layer table at word 64 (8 words per layer), a tensor
//     directory at word 512 (8 words per tensor, in the order the forward pass reads them)
//   ids: E global token ids (u32) | strs: per local id one length byte + the piece's bytes
//   norms: per layer attn_norm, q_norm, k_norm, post_attention_norm, ffn_norm, post_ffw_norm,
//     post_norm, out_scale (+3 pad) as f32; then output_norm
//   rows: per local id: emb int8[dim], ple int8[L*256], emb f16 scales, ple f16 scales (16-aligned)
//   stream: the tensors read once per pass over the weights, each as units of R rows:
//     [R/8 blocks of [G groups][32][8 rows] int8][R x G f16 scales, row-major], 16-aligned.
//     R = the most rows whose weights fit the stage (--stage bytes). The MLP of a layer is stored
//     in chunks of at most 6144: ffn_gate rows, ffn_up rows, then the ffn_down columns that read
//     them (the engine sums the chunks), so a 12288-wide layer needs a 6144-wide buffer per token.
//     Each tensor starts on a 512-byte boundary.
import { GGUF, toF16 } from "./gguf.ts";
import { openSync, writeSync, closeSync, readFileSync } from "node:fs";

const args = Bun.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const [model, outPath] = args;
if (!model || !outPath) { console.error("usage: bun tools/gemma-export.ts MODEL.gguf OUT.bin [--vocab V.json] [--prompts P.json] [--layers N] [--stage BYTES]"); process.exit(1); }
const g = new GGUF(model);
const A = "gemma4.";
const kv = (k: string) => g.kv[A + k];
const dim: number = kv("embedding_length"), Lall: number = kv("block_count");
const L = Number(opt("--layers", String(Lall)));
const nHead: number = kv("attention.head_count"), hdFull: number = kv("attention.key_length"), hdSwa: number = kv("attention.key_length_swa");
const pleDim: number = kv("embedding_length_per_layer_input"), window: number = kv("attention.sliding_window");
const swaPat: boolean[] = kv("attention.sliding_window_pattern"), ffArr: number[] = kv("feed_forward_length");
const kvLayers = Lall - kv("attention.shared_kv_layers");
const eps: number = kv("attention.layer_norm_rms_epsilon"), softcap: number = kv("final_logit_softcapping");
const GS = 32, STAGE = Number(opt("--stage", "49152")), NMAX = 6144;
const ropeFreqs = g.rowsF32("rope_freqs.weight");
const rotPairsFull = ropeFreqs.findIndex(v => v !== 1);
if (kv("attention.head_count_kv") !== 1) throw new Error("expects one KV head");

// ---- vocabulary: head rows first (the --vocab set, sorted), then the prompts' other tokens
const vocab: number[] = (JSON.parse(readFileSync(opt("--vocab", "tools/gemma4-vocab.json")!, "utf8")).ids as number[]).slice().sort((a, b) => a - b);
const inSet = new Set(vocab);
const extra = new Set<number>();
if (opt("--prompts")) for (const p of JSON.parse(readFileSync(opt("--prompts")!, "utf8")).prompts) for (const id of p.ids) if (!inSet.has(id)) extra.add(id);
const ids = [...vocab, ...[...extra].sort((a, b) => a - b)];
const V = vocab.length, Vp = (V + 7) & ~7, E = ids.length;
const tokens: string[] = g.kv["tokenizer.ggml.tokens"], ttype: number[] = g.kv["tokenizer.ggml.token_type"];
const special = (s: string) => ids.indexOf(tokens.indexOf(s));
const SPACE_MARK = String.fromCharCode(0x2581);
function piece(id: number): Buffer {
  const s = tokens[id];
  if (ttype[id] === 3 || (ttype[id] === 4 && /^<.*>$/.test(s))) return Buffer.alloc(0); // control / marker tokens print nothing
  const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(s);
  if (m) return Buffer.from([parseInt(m[1], 16)]);
  return Buffer.from(s.replaceAll(SPACE_MARK, " "), "utf8");
}

// ---- output helpers
// --debug-f32 PATH: host-only debug file, little-endian floats: the per-layer input rows (E x L*256)
// before rounding, then per layer inp_gate (256 x dim) and proj (dim x 256) as in the GGUF
const dbgFd = opt("--debug-f32") ? openSync(opt("--debug-f32")!, "w") : -1;
let dbgPos = 0;
const fd = openSync(outPath, "w");
let pos = 0;
const put = (b: Buffer | Uint8Array) => { writeSync(fd, b, 0, b.length, pos); pos += b.length; };
const align = (a: number) => { const p = Math.ceil(pos / a) * a; if (p > pos) put(Buffer.alloc(p - pos)); };
const be32 = (v: number) => { const b = Buffer.alloc(4); b.writeUInt32BE(v >>> 0); return b; };
const f32be = (a: ArrayLike<number>) => { const b = Buffer.alloc(4 * a.length); for (let i = 0; i < a.length; i++) b.writeFloatBE(a[i], 4 * i); return b; };
const fbits = (x: number) => { const b = Buffer.alloc(4); b.writeFloatBE(x); return b.readUInt32BE(); };

// ggml quantize_row_q8_0_ref: d = amax/127 (stored as f16), q = round(x / d)
function q8(x: Float32Array): { q: Int8Array; d: Uint16Array } {
  const q = new Int8Array(x.length), d = new Uint16Array(x.length / GS);
  for (let b = 0; b < x.length / GS; b++) {
    let amax = 0; for (let j = 0; j < GS; j++) amax = Math.max(amax, Math.abs(x[b * GS + j]));
    const dd = Math.fround(amax / 127), id = dd ? Math.fround(1 / dd) : 0;
    d[b] = toF16(dd);
    for (let j = 0; j < GS; j++) { const v = Math.fround(x[b * GS + j] * id); q[b * GS + j] = Math.sign(v) * Math.floor(Math.abs(v) + 0.5); }
  }
  return { q, d };
}

// rows of a weight tensor as int8 + f16 scales (exact for Q8_0); col0/ncol pick a column slice
function weightRows(name: string, r0: number, nr: number, col0: number, ncol: number): { q: Int8Array; d: Uint16Array } {
  const t = g.t(name), n = t.dims[0];
  const { q, d } = t.type === 8 ? g.rowsQ8(name, r0, nr) : q8(g.rowsF32(name, r0, nr));
  if (col0 === 0 && ncol === n) return { q, d };
  const qs = new Int8Array(nr * ncol), ds = new Uint16Array(nr * ncol / GS);
  for (let r = 0; r < nr; r++) {
    qs.set(q.subarray(r * n + col0, r * n + col0 + ncol), r * ncol);
    ds.set(d.subarray((r * n + col0) / GS, (r * n + col0 + ncol) / GS), r * ncol / GS);
  }
  return { q: qs, d: ds };
}

type Dir = { kind: number; layer: number; off: number; n: number; d: number; R: number };
const dir: Dir[] = [];
// one streamed tensor: d output rows of n inputs (a source row of -1 is zero: the head's padding)
function streamTensor(kind: number, layer: number, name: string, srcRows: number[] | null, d: number, col0: number, n: number, row0 = 0) {
  const G = n / GS, R = Math.max(8, Math.min(Math.floor(STAGE / n / 8) * 8, Math.floor(65536 / (G * 32)) * 8));
  if (R * n > STAGE) throw new Error("stage too small for n=" + n);
  dir.push({ kind, layer, off: pos, n, d, R });
  for (let u0 = 0; u0 < d; u0 += R) {
    const rows = Math.min(R, d - u0);
    let q: Int8Array, s: Uint16Array;
    if (srcRows) {
      q = new Int8Array(rows * n); s = new Uint16Array(rows * G);
      for (let r = 0; r < rows; r++) { const src = srcRows[u0 + r]; if (src < 0) continue; const w = weightRows(name, src, 1, col0, n); q.set(w.q, r * n); s.set(w.d, r * G); }
    } else ({ q, d: s } = weightRows(name, row0 + u0, rows, col0, n));
    const wb = Buffer.alloc(rows * n);
    for (let b = 0; b < rows / 8; b++) for (let gi = 0; gi < G; gi++) for (let k = 0; k < GS; k++) {
      const o = ((b * G + gi) * GS + k) * 8, src = (b * 8) * n + gi * GS + k;
      for (let r = 0; r < 8; r++) wb[o + r] = q[src + r * n] & 255;
    }
    const sb = Buffer.alloc(rows * G * 2);
    for (let i = 0; i < rows * G; i++) sb.writeUInt16BE(s[i], 2 * i);
    put(wb); put(sb); align(16);
  }
  align(512); // every tensor is a whole number of SD sectors (the N64 reads them into a ring in cart SDRAM)
}

// ---- header placeholder, ids, strings
put(Buffer.alloc(65536));
const offIds = pos; put(Buffer.concat(ids.map(be32))); align(512);
const offStrs = pos; { const parts: Buffer[] = []; for (const id of ids) { const p = piece(id).subarray(0, 255); parts.push(Buffer.from([p.length]), p); } put(Buffer.concat(parts)); }
const strsBytes = pos - offStrs; align(512);

// ---- norms
const offNorms = pos, normOffs: number[] = [];
for (let l = 0; l < L; l++) {
  const hd = swaPat[l] ? hdSwa : hdFull, P = "blk." + l + ".", hasKv = l < kvLayers;
  normOffs.push(pos);
  put(f32be(g.rowsF32(P + "attn_norm.weight")));
  put(f32be(g.rowsF32(P + "attn_q_norm.weight")));
  put(f32be(hasKv ? g.rowsF32(P + "attn_k_norm.weight") : new Float32Array(hd)));
  for (const nm of ["post_attention_norm", "ffn_norm", "post_ffw_norm", "post_norm"]) put(f32be(g.rowsF32(P + nm + ".weight")));
  put(f32be([g.rowsF32(P + "layer_output_scale.weight")[0], 0, 0, 0]));
}
const offOutNorm = pos; put(f32be(g.rowsF32("output_norm.weight")));
const normsBytes = pos - offNorms; align(512);

// ---- token rows: embedding (exact Q8_0) + per-layer input computed in float
const offRows = pos;
const plePer = Lall * pleDim, rowBytes = Math.ceil((dim + plePer + (dim + plePer) / GS * 2) / 16) * 16;
{
  console.error("per-layer inputs for " + E + " tokens...");
  const Wp = g.rowsF32("per_layer_model_proj.weight"); // [plePer rows][dim]
  const ppn = g.rowsF32("per_layer_proj_norm.weight");
  const s1 = Math.sqrt(pleDim) / Math.SQRT2, s2 = 1 / Math.SQRT2;
  const B = 16;
  for (let t0 = 0; t0 < E; t0 += B) {
    const nb = Math.min(B, E - t0);
    const embs: Float32Array[] = [], embq: { q: Int8Array; d: Uint16Array }[] = [];
    for (let j = 0; j < nb; j++) { embq.push(g.rowsQ8("token_embd.weight", ids[t0 + j], 1)); embs.push(g.rowsF32("token_embd.weight", ids[t0 + j], 1)); }
    const proj = embs.map(() => new Float64Array(plePer));
    for (let r = 0; r < plePer; r++) {
      const w = Wp.subarray(r * dim, r * dim + dim);
      for (let j = 0; j < nb; j++) { const e = embs[j]; let s = 0; for (let i = 0; i < dim; i++) s += w[i] * e[i]; proj[j][r] = s; }
    }
    for (let j = 0; j < nb; j++) {
      const id = ids[t0 + j], pe = g.rowsF32("per_layer_token_embd.weight", id, 1), x = new Float32Array(plePer);
      for (let l = 0; l < Lall; l++) {
        let ss = 0; for (let i = 0; i < pleDim; i++) { const v = proj[j][l * pleDim + i]; ss += v * v; }
        const sc = 1 / Math.sqrt(ss / pleDim + eps);
        for (let i = 0; i < pleDim; i++) x[l * pleDim + i] = proj[j][l * pleDim + i] * sc * ppn[i] * s2 + pe[l * pleDim + i] * s1;
      }
      if (dbgFd >= 0) { const b = Buffer.alloc(4 * plePer); for (let i = 0; i < plePer; i++) b.writeFloatLE(x[i], 4 * i); writeSync(dbgFd, b, 0, b.length, dbgPos); dbgPos += b.length; }
      const pq = q8(x), row = Buffer.alloc(rowBytes);
      for (let i = 0; i < dim; i++) row[i] = embq[j].q[i] & 255;
      for (let i = 0; i < plePer; i++) row[dim + i] = pq.q[i] & 255;
      let o = dim + plePer;
      for (let i = 0; i < dim / GS; i++, o += 2) row.writeUInt16BE(embq[j].d[i], o);
      for (let i = 0; i < plePer / GS; i++, o += 2) row.writeUInt16BE(pq.d[i], o);
      put(row);
    }
    if ((t0 / B) % 40 === 0) console.error("  " + (t0 + nb) + " / " + E);
  }
}
align(512);

// ---- the stream
if (dbgFd >= 0) for (let l = 0; l < L; l++) for (const nm of ["inp_gate", "proj"]) { const f = g.rowsF32("blk." + l + "." + nm + ".weight"); const b = Buffer.from(f.buffer, f.byteOffset, f.byteLength); writeSync(dbgFd, b, 0, b.length, dbgPos); dbgPos += b.length; }
if (dbgFd >= 0) closeSync(dbgFd);
const offStream = pos, layerTab: number[][] = [];
for (let l = 0; l < L; l++) {
  const P = "blk." + l + ".", hd = swaPat[l] ? hdSwa : hdFull, ff = ffArr[l], first = dir.length, hasKv = l < kvLayers;
  streamTensor(0, l, P + "attn_q.weight", null, nHead * hd, 0, dim);
  if (hasKv) { streamTensor(1, l, P + "attn_k.weight", null, hd, 0, dim); streamTensor(2, l, P + "attn_v.weight", null, hd, 0, dim); }
  streamTensor(3, l, P + "attn_output.weight", null, dim, 0, nHead * hd);
  for (let c = 0; c < ff; c += NMAX) { // the MLP in chunks of 6144: gate rows, up rows, the matching ffn_down columns
    const w = Math.min(NMAX, ff - c);
    streamTensor(4, l, P + "ffn_gate.weight", null, w, 0, dim, c);
    streamTensor(5, l, P + "ffn_up.weight", null, w, 0, dim, c);
    streamTensor(6, l, P + "ffn_down.weight", null, dim, c, w);
  }
  streamTensor(8, l, P + "inp_gate.weight", null, pleDim, 0, dim);
  streamTensor(9, l, P + "proj.weight", null, dim, 0, pleDim);
  const src = hasKv ? l : kvLayers - (swaPat[l] ? 2 : 1);
  layerTab.push([swaPat[l] ? 0 : 1, hasKv ? 1 : 0, src, ff, hd, normOffs[l], first, dir.length - first]);
  console.error("layer " + l + " done, " + (pos / 1048576).toFixed(0) + " MB");
}
const headRows = Array.from({ length: Vp }, (_, i) => i < V ? vocab[i] : -1);
streamTensor(15, -1, "token_embd.weight", headRows, Vp, 0, dim);
const streamBytes = pos - offStream;
align(512);
const total = pos;

// ---- header
const H = Buffer.alloc(65536);
const words: number[] = [0x4e363447, 1, dim, L, nHead, hdSwa, hdFull, pleDim, window, kvLayers, GS, V, E,
  fbits(kv("rope.freq_base_swa")), fbits(kv("rope.freq_base")), rotPairsFull, fbits(eps), fbits(softcap), STAGE, dir.length, total,
  offIds, offStrs, strsBytes, offNorms, normsBytes, offOutNorm, offRows, rowBytes, offStream, streamBytes,
  special("<bos>"), special("<eos>"), special("<turn|>"), tokens.length, Lall, Vp];
words.forEach((w, i) => H.writeUInt32BE(w >>> 0, 4 * i));
layerTab.forEach((t, l) => t.forEach((w, i) => H.writeUInt32BE(w >>> 0, 4 * (64 + 8 * l + i))));
if (512 + 8 * dir.length > 16384) throw new Error("directory too large");
dir.forEach((t, i) => [t.kind, t.layer, t.off, t.n, t.d, t.R, 0, 0].forEach((w, j) => H.writeUInt32BE(w >>> 0, 4 * (512 + 8 * i + j))));
writeSync(fd, H, 0, H.length, 0);
closeSync(fd);
console.log(outPath + ": " + L + " layers, head " + V + " rows, " + E + " token rows (" + extra.size + " from prompts), " +
  (streamBytes / 1048576).toFixed(1) + " MB streamed per pass, rows " + ((E * rowBytes) / 1048576).toFixed(1) + " MB, norms " + (normsBytes / 1024).toFixed(0) + " KB, total " + (total / 1048576).toFixed(1) + " MB");

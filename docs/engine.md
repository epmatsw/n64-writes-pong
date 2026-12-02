# The engine: Gemma-4-E2B on the Nintendo 64

How `src/llm/gemma.c` computes Gemma-4-E2B, where everything lives on the console, and the exact
integer arithmetic of the RSP kernels. The README has the overview; this is the reference.

Sources for the model: the GGUF metadata and tensor table of `gemma-4-E2B-it-Q8_0.gguf` (read with
`tools/gguf.ts`) and llama.cpp at commit cd959bae9: `src/models/gemma4.cpp`, `llama-graph.cpp`
(`build_norm`, `build_ffn`, `build_attn_mha`, `build_inp_embd`), `llama-hparams.{h,cpp}`,
`llama-model.cpp` (rope type, KV reuse). The forward pass below is what llama.cpp computes; the
engine follows it.

## Shapes

| | value |
|---|---|
| width | 1536 |
| layers | 35 |
| query heads / key-value heads | 8 / 1 (one K and one V head shared by all 8) |
| layer kinds | global (full attention) at l % 5 == 4: layers 4, 9, 14, 19, 24, 29, 34; the other 28 are local (sliding window) |
| head size | local 256 (q 2048, k 256, v 256); global 512 (q 4096, k 512, v 512) |
| MLP width | 6144 in layers 0-14, 12288 in layers 15-34 ("double-wide") |
| vocabulary | 262,144, tied: the output head is `token_embd` |
| per-layer input width | 256 per layer (35 x 256 = 8960 per token) |
| sliding window | 512 (the Pong ROM runs with 384) |
| own KV cache | layers 0-14 only (`shared_kv_layers` = 20) |
| RMSNorm eps | 1e-6 |
| final logit softcap | 30 |
| RoPE | NEOX (rotate halves); local: base 10000 over all 256 dims; global: base 1e6, n_rot 512 with `rope_freqs` |

File: 1896M body weights, 403M head/embedding, 2349M per-layer-embedding table (Q8_0, 8.5 bits).

## The forward pass, step by step

Token input (`x` is 1536 floats):

1. `x = token_embd[t] * sqrt(1536)` (embedding scaling).
2. Per-layer inputs (PLE), 35 vectors of 256 for this token:
   `ple = per_layer_token_embd[t] * sqrt(256) / sqrt(2) + rmsnorm256(per_layer_model_proj @ token_embd[t]) * per_layer_proj_norm / sqrt(2)`.
   llama.cpp writes the second term as `rmsnorm(W @ x, eps * 1536)`, which is the same as the norm
   of `W @ token_embd[t]` with eps. The rmsnorm is per 256-slice (one per layer).
   **Both terms depend on the token id only**, so the exporter computes the whole 8960-vector per
   kept token on the Mac and stores it as one table row: `per_layer_model_proj` (13.8M BF16
   weights) never reaches the N64.

Layer l (x in, x out):

3. `h = rmsnorm(x) * attn_norm`. All norm weights in the GGUF already include Gemma's "1 +":
   every norm is a plain multiply (attn_norm values are about 8-12, q_norm about 1).
4. `q = Wq h`, per head `q = rmsnorm(q) * q_norm` (QK-norm), then RoPE.
5. Layers 0-14 only: `k = rmsnorm(Wk h) * k_norm`, RoPE; `v = rmsnorm(Wv h)` with **no weight**;
   both go to this layer's cache. Layers 15-34 have `attn_k`/`attn_v` tensors in the file but do not
   use them: a local layer reads layer 13's cache, a global one layer 14's
   (`kv_source = n_layer_kv_from_start - (swa ? 2 : 1)`). They are not exported.
6. Attention: `softmax(q . k)` with **scale 1.0** (no 1/sqrt(d); QK-norm takes its place), no
   attention softcap. Causal; in local layers a key at position p is visible from position i when
   `i - p < 512` (512 keys including the token itself).
7. `o = Wo attn`, `o = rmsnorm(o) * post_attention_norm`, `x = x + o`.
8. MLP: `f = rmsnorm(x) * ffn_norm`; `m = gelu_tanh(Wgate f) * (Wup f)` (GEGLU, tanh
   approximation; ggml's `geglu`); `m = Wdown m`; `m = rmsnorm(m) * post_ffw_norm`; `x = x + m`.
9. PLE: `g = gelu_tanh(inp_gate x) * ple[l]` (256), `p = proj g` (1536),
   `p = rmsnorm(p) * post_norm`, `x = x + p`. (`inp_gate` and `proj` are F32 in the GGUF.)
10. `x = x * layer_output_scale[l]` (one scalar per layer: 0.018 in layer 0, 0.17-0.5 later).

Output:

11. `x = rmsnorm(x) * output_norm`; logits = `token_embd @ x`; `logits = 30 * tanh(logits / 30)`.
    The post-norm `x` is also what the MTP drafter reads (`h_nextn`).

## RoPE details

NEOX pairs dimension i with i + n_rot/2. theta_i = pos * base^(-2i / n_rot) / freq_factor_i.

- Local layers: n_rot = 256 = head size, base 10000, no factors.
- Global layers: n_rot = 512 = head size, base 1e6, `rope_freqs` = 1.0 for the first 64 pairs and
  1e30 for the other 192: only 128 of the 512 dimensions rotate ("proportional" / partial RoPE);
  the rest get theta ~ 1e-27, i.e. cos 1 and sin 0 in float.

## What this asks of an engine, next to a plain Llama-style model

| feature | Llama-style model | Gemma-4-E2B |
|---|---|---|
| norms | 2 per layer | 7 per layer (+ QK-norm per head, V norm without weight) |
| attention scale | 1/sqrt(head) | 1.0 |
| head size | one | 256 local, 512 global; q width differs per layer |
| KV | every layer | 15 layers own a cache (12 local x 256, 3 global x 512); 20 reuse layer 13/14's |
| window | none | 512 in 28 layers (ring buffer of the last 512 positions) |
| RoPE | interleaved pairs, one base | NEOX halves; two bases; partial rotation in global layers |
| MLP | SwiGLU | GEGLU (tanh GELU), width per layer |
| extra per layer | none | PLE gate/projection/norm, output scalar |
| embedding | plain | x sqrt(1536); plus a 35x256 per-token table |
| head | logits | tied, softcap 30 |
| vocabulary | tens of thousands | 262k: cut to 2,436 rows (`tools/gemma4-vocab.json`) for the head; embedding/PLE rows kept for those plus the prompt's tokens |

Consequences worth having in mind:

- **Prefill can skip layers 15-34 for every prompt token but the last** (llama.cpp's `prune_shared`):
  those layers write no cache, so only the token whose logits are wanted needs them. Exact, and it
  cuts a prompt token to layers 0-14: about 29% of the body's bytes.
- The 20 shared layers still attend (with their own q) over the shared cache: attention runs in all
  35 layers.
- `ffn_down` of layers 15-34 has n = 12288 inputs, more than a stage buffer holds for 8 rows: the
  exporter stores the MLP in chunks (gate rows, up rows and the matching `ffn_down` columns, 6,144 wide).
- Q8_0 weights are int8 in blocks of 32 with an f16 scale. With GS = 32 our row-blocked int8 format
  holds them **exactly** (values and scales), so the only differences from llama.cpp's CPU path
  are activation rounding and summation order.

## Tokens

`<bos>` 2, `<eos>` 1, `<|turn>` 105, `<turn|>` 106. Pieces use "▁" for a space and `<0xNN>` byte
tokens. The chat template (no thinking) is `<bos><|turn>user\n...<turn|>\n<|turn>model\n`.

## On the console (llmgemma.z64)

**Where things live.** The exported file (`tools/gemma-export.ts`, 2,012,241,920 bytes) is
`sd:/n64-llm/gemma.bin`. At boot the part before the weight stream (64 KB header, token strings,
1.1 MB of norms, 26.2 MB of token rows: embedding + per-layer inputs for 2,466 tokens; 28,087 KB in
all) is read into cart SDRAM at 0x10200000 and stays there: a token's row and a layer's norms are PI
reads from it. The drafter (`gemma-mtp.bin`, 11,147 KB) is resident after it. The weight stream
(1,891.6 MiB: layers 0-14 571 MiB, layers 15-34 1,316 MiB, the cut head 3.8 MiB) goes through a
16,000 KB ring in the rest of SDRAM, 0x12860000-0x13800000 (IS-Viewer and libdragon's USB buffer are
above). SD reads of 1 MB run ahead of the PI, in the order the pass reads the tensors (a prompt pass
wraps after layer 14). Each tensor is stored as units of R rows (weights in the RSP's blocked layout,
then their f16 scales) that fit a 48 KB stage buffer; `rspmm_gemma.c` keeps three stage buffers
filled by PI DMAs from the ring while the RSP multiplies. Cart SDRAM holds only weights and, during a
checkpoint, the staging copy of what is being written to the card; every activation, the KV cache
and all scratch are in RDRAM.

**RDRAM** (8 MB with the Expansion Pak; the heap is 7,722 KB after code, data and stack). The Pong
ROM's boot log, emulated:

```
[gm] heap KB: display+libdragon 121, rsp 27, sd 1, model state 1505 (batch slots 12 x 117), stream 166, run 14, KV+scores 5850
[gm] ctx 2112, window 384, batch 12: KV 7098 KB, heap 7684 of 7722 KB
[gm] cache: 1584 positions + 11 segments of 48 in the batch slots; 11 drafts per pass at most
[gm] heap after the cache: 39888 bytes free, largest malloc 29760
```

| | KB |
| --- | --- |
| libdragon + one 256x240 16-bit framebuffer (the ROM draws with the CPU; rspq's RDP buffers are freed) | 121 |
| RSP: rspq, attention q buffer, raw sum buffers | 27 |
| model state: 12 batch slot blocks of 117 KB, norms, token row, token strings, ids | 1,505 |
| stream: 3 x (48 KB stage + 3 KB scales), 2 weight-scale buffers | 166 |
| run: prompt ids, checkpointed state, logprob row | 14 |
| KV + scores: 12 local layers x 400 ring slots x 416 B, 3 global layers x 1,584 positions x 832 B, scores 2,112 x 18 B | 5,850 |

K is q8_0 (int8 + f16 scale per 32) and V q4_0, both after llama.cpp's Hadamard rotation: 416 bytes
per position in a local layer (head 256), 832 in a global one (head 512). A local layer keeps a ring
of the last 384 positions (plus the pass's batch); a global layer keeps every position.

**The cache borrows the batch slots** (`kseg`, `gm_kcap` in `gemma.c`). The three global layers'
caches are segmented: segment 0 holds positions [0, 1,584) and 11 more segments of 48 positions live
in the buffers of batch slots 11, 10, ..., 1. A pass may use batch slot j only while segment 12 - j
holds no position, so drafts per pass = min(11, (2,112 - pos - 1) / 49): K falls from 11 to 0 as the
cache fills, and the last position is 2,111. Scores, softmax order and the exact integer value sums
do not depend on the segmenting.

**Prompt passes** run layers 0-14 only for every prompt token but the last (llama.cpp's
`prune_shared`; exact, because layers 15-34 write no cache): 571 MiB per pass instead of 1,892, 12
tokens per pass.

## Draft and verify, sampling, checkpoints

**Drafter.** `gemma-mtp.bin` (`tools/gemma-mtp-export.ts`, from llama.cpp's `gemma4-assistant`
GGUF) holds the MTP head: `pre_projection` (3072 -> 256 over [embd(t) * sqrt(1536), h]), 4 layers
(local, local, local, global: q 1024 / 1024 / 1024 / 2048, 4 heads, QK-norm, RoPE as the big model's
local / global layers, scale 1, no K/V of their own: they attend over the big model's layer-13 and
layer-14 caches), GEGLU MLP of 2048, post norms and output scale as the big model, then
`output_norm`, the 256-wide token table cut to the 2,436 tokens, and `post_projection` (256 -> 1536)
for the next step's h. The big model's h is its post-`output_norm` hidden state of the last accepted
position. All draft steps of a pass use the position of the token being drafted from and see the
cache up to the position before it. One pass then feeds the last token and the K drafts through all
35 layers, and a draft is kept while it equals the token chosen from the model's own logits at that
position. The output is the one plain decoding gives (gate `gemmaspec`).

**Sampling** is llama.cpp's default chain: the 40 highest logits of the 2,436 tokens (ties by id),
top-p 0.9 and min-p 0.05 on their softmax, temperature 0.7, then one xorshift64* draw per emitted
token. With drafts the token at each position is still drawn from the model's distribution with that
position's draw, so the same seed gives the same program with and without drafts.

**Checkpoint** (`-DGM_CKPT`, `gemma_ckpt.inc`): `sd:/n64-llm/gemma-ckpt.bin`, made on the host (16 MB
of zeros, two 8 MB slots), so the ROM only rewrites sectors of a file that exists and never touches
the FAT. At a pass boundary the payload (run state with the token history, then every cache: segment
0, V's scale exponents and every extra segment; 7.1 MB) is staged in cart SDRAM and written to the
slot the last checkpoint did not use; the header (sector 0 of the slot: magic, version, sequence,
configuration hash, payload bytes, payload checksum, header checksum) goes last. Header and payload
are read back from the card and compared; a checkpoint counts only then. At boot the valid header
with the higher sequence number and a matching configuration is loaded if its payload checksum
matches, else the other slot. A checkpoint of another configuration stops the boot (`OTHER RUN / ON
CARD`) rather than being overwritten.

**Output file** `sd:/n64-llm/gemma-out.txt` (64 KB of spaces made on the host, rewritten in place):
at boot, at every checkpoint and at the end the ROM writes a status header (DONE or RUNNING, seed,
tokens, passes, position, elapsed time on the console's clock, the divergence alarm's state, SD
error counters), the token ids, then the program text. `tools/gemma-decode.ts` rebuilds the program
from the ids.

**Divergence alarm.** `rom:/hashes.bin` (`tools/gemma-hashes.ts`) holds a host run's hash per prompt
pass and per token. The ROM computes the same hashes, compares and shows `MATCH n` or `DIV Pn` /
`DIV Tn`; the table is never fed back into the run.

**SD faults.** A read that errors, or is busy past 10 s, is repeated up to 3 times; busy for 120 s
or 4 failures stops with `SD ERROR / POWER OFF`. Failed writes never stop the run (gate
`gemmafault`).

## RSP kernels and their integer semantics

Everything below is written in the shared part of `src/llm/gemma.c`, so the host build computes the
same integers as the RSP and the float steps around them in the same order (gate `gemmabitexact`:
host logits hashes == N64). `-DGM_ATTN_CHECK` / `-DGM_MM_CHECK` make the ROM assert that the RSP's
sums equal those C loops.

**Matmul (rsp_matmul.S MatmulSCmd; gm_fix_x, gm_fix_w, host mm).** A tensor's inputs come in chunks
of 8 groups of 32 (256 inputs; every Gemma width is a multiple). For an f16 scale h >= 0 with
exponent field e (a subnormal's e counts as 1) and mantissa m (with its implicit bit for e > 0),
and E the largest e among the chunk's 8 scales: fix(h) = (m << 4) >> (E - e), 0 when E - e > 15,
so fix = h * 2^(29 - E) floored, at most 32,752.
- Activations (per position and tensor): q8_0 as llama.cpp, x8 and its f16 scale per group;
  x16 = (x8 * fix(xs_g) + 64) >> 7 (arithmetic shift), Ex_c = E of the chunk.
- Weights (per unit of R rows, once for every position of the pass): WS[r][g] = fix(ws_rg) with
  Ew_rc = E of row r's 8 scales in chunk c.
- RSP: is16 = sum of the group's 32 w * x16 (VMACF of lpv's w << 8, so the accumulator holds
  is16 * 2^9); then P[r][c] = sum over the chunk's groups of floor(is16 * WS / 128), exact in the
  48-bit accumulator (VMADH HI*WS + VMADN MD*WS + VMADL LO*WS of the group's accumulator parts).
- CPU: out[r] = sum over c in order of (float)P[r][c] * (2^(Ew_rc - 22) * 2^(Ex_c - 22)), each
  power of two built from its bits; then the same "=", "+=" or gelu(.)* as before.
- Error against the double sums of the q8 products: 5.9e-5 RMS (host `GM_MCHK=1`).

**Attention scores (MatmulCmd, one x per head).** K is int8 [slots/8][hd][8]: the matmul's
blocked rows with slots as rows. The RSP gives each (slot, block of 32) sum of q8 * k8 exactly; the
CPU adds (float)is * (q scale * k scale) over the blocks in order as before (unchanged arithmetic).

**Attention values (AttnVCmd).** Softmax as before in position order (e = exp(s - max), inv =
1 / sum of e). P[h][slot] = (int)(e * 32767 + 0.5) for slots in the window, 0 elsewhere (stored
as int16 over the head's own scores). V's q4_0 scale d is stored as D = round(d * 2^k) (gm_qd,
halves away from zero) with k per (layer, block of 32 dims), 15 at first; when a new |D| would
pass 32,767 every D of that block is halved (x >= 0: (x + 1) >> 1, else -((-x + 1) >> 1)) and k
drops by one, until it fits. Per head and block: w = (2 * P * D + 32768) >> 16 (VMULF),
acc[i] = sum over slots of w * nibble_i (0..15), ws = sum of w (exact in 32 bits); the CPU gives
o[i] = (float)(acc[i] - 8 ws) * ((inv * 0x1.0002p-13f) * 2^(13 - k)), then the inverse Hadamard
per 64 as before. Error against the float sums of the same quantized values: 1.4e-4 RMS (host
`GM_VCHK=1`; `GM_VCHK=2` runs on the float values instead).

// gemma-ref.ts: llama.cpp (llama-server) as the reference for the Gemma engine.
//
//   bun tools/gemma-ref.ts prompts MODEL.gguf OUT.json
//       tokenizes the gate prompts (chat template, thinking off) and the Pong prompt
//       (tools/gemma-pong-prompt.txt) into {prompts: [{name, ids}]}
//   bun tools/gemma-ref.ts promptbin PROMPTS.json NAME OUT.bin   (the ROM's rom:/prompt.bin)
//   bun tools/gemma-ref.ts tokenize MODEL.gguf OUT.json NAME=FILE...   raw text files (special tokens parsed, BOS added,
//       as the Pong prompt) into {prompts: [{name, ids}]}
//   bun tools/gemma-ref.ts gen MODEL.gguf PROMPTS.json NAME N [--vocab V.json] [--sargs "..."] [--json]
//       greedy N tokens from prompt NAME with every token outside the vocabulary set forbidden,
//       printing the ids and, per step, the top 5 (id, logprob) llama.cpp reports
// The server runs on the CPU (-ngl 0) unless --sargs says otherwise.
import { spawn } from "bun";
import { readFileSync, writeFileSync } from "node:fs";

const args = Bun.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const cmd = args[0], model = args[1];
const port = Number(opt("--port", String(8300 + (process.pid % 500))));
const sargs = (opt("--sargs", "") ?? "").split(" ").filter(Boolean);
export const QUESTIONS: Record<string, string> = {
  max: "Write a C function that returns the larger of two ints.",
  paris: "What is the capital of France? Answer in one sentence.",
  loop: "Write a C for loop that adds the numbers 1 to 10 into an int called sum.",
};

async function server() {
  const p = spawn(["llama-server", "-m", model, "-c", opt("--ctx", "4096")!, "--parallel", "1", "--port", String(port), "-ngl", "0", "--no-webui", ...sargs], { stdout: "ignore", stderr: "ignore" });
  const base = "http://127.0.0.1:" + port;
  for (let i = 0; i < 600; i++) { try { if ((await fetch(base + "/health")).ok) break; } catch {} if (p.exitCode !== null) throw new Error("llama-server exited"); await Bun.sleep(300); }
  const post = async (path: string, body: any) => (await fetch(base + path, { method: "POST", body: JSON.stringify(body) })).json() as Promise<any>;
  return { p, post };
}

if (cmd === "prompts") {
  const { p, post } = await server();
  const out: { name: string; ids: number[] }[] = [];
  for (const [name, q] of Object.entries(QUESTIONS)) {
    const t = await post("/apply-template", { messages: [{ role: "user", content: q }], chat_template_kwargs: { enable_thinking: false } });
    const ids = (await post("/tokenize", { content: t.prompt, add_special: true, parse_special: true })).tokens as number[];
    out.push({ name, ids });
  }
  const pong = readFileSync(new URL("./gemma-pong-prompt.txt", import.meta.url), "utf8");
  out.push({ name: "pong", ids: (await post("/tokenize", { content: pong, add_special: true, parse_special: true })).tokens });
  p.kill(9);
  writeFileSync(args[2], JSON.stringify({ prompts: out }));
  for (const o of out) console.log(o.name + ": " + o.ids.length + " tokens, starts " + o.ids.slice(0, 6).join(","));
} else if (cmd === "tokenize") {
  const { p, post } = await server();
  const out: { name: string; ids: number[] }[] = [];
  for (const a of args.slice(3).filter(a => a.includes("="))) {
    const [name, f] = a.split("=");
    out.push({ name, ids: (await post("/tokenize", { content: readFileSync(f, "utf8"), add_special: true, parse_special: true })).tokens });
  }
  p.kill(9);
  writeFileSync(args[2], JSON.stringify({ prompts: out }));
  for (const o of out) console.log(o.name + ": " + o.ids.length + " tokens");
} else if (cmd === "gen") {
  const prompts = JSON.parse(readFileSync(args[2], "utf8")).prompts as { name: string; ids: number[] }[];
  const pr = prompts.find(x => x.name === args[3]); if (!pr) throw new Error("no prompt " + args[3]);
  const N = Number(args[4]);
  const v = JSON.parse(readFileSync(opt("--vocab", "tools/gemma4-vocab.json")!, "utf8"));
  const keep = new Set<number>(v.ids), bias: [number, boolean][] = [];
  for (let id = 0; id < v.n_vocab; id++) if (!keep.has(id)) bias.push([id, false]);
  const { p, post } = await server();
  const r = await post("/completion", { prompt: pr.ids, n_predict: N, temperature: 0, top_k: 1, n_probs: Number(opt("--nprobs", "5")), logit_bias: bias, cache_prompt: false, stop: [], ignore_eos: false, return_tokens: true });
  p.kill(9);
  const steps = (r.completion_probabilities ?? []).map((s: any) => ({ id: s.id, top: (s.top_logprobs ?? []).map((t: any) => [t.id, t.logprob]) }));
  const res = { name: pr.name, n_prompt: pr.ids.length, ids: r.tokens ?? steps.map((s: any) => s.id), text: r.content, steps };
  if (args.includes("--json")) console.log(JSON.stringify(res));
  else { console.log(res.ids.join(",")); console.log(JSON.stringify(res.text)); }
} else if (cmd === "promptbin") { // promptbin PROMPTS.json NAME OUT.bin: int32 count + global ids, big-endian (rom:/prompt.bin)
  const pr = (JSON.parse(readFileSync(args[1], "utf8")).prompts as { name: string; ids: number[] }[]).find(x => x.name === args[2]);
  if (!pr) throw new Error("no prompt " + args[2]);
  const b = Buffer.alloc(4 * (pr.ids.length + 1)); b.writeUInt32BE(pr.ids.length, 0); pr.ids.forEach((id, i) => b.writeUInt32BE(id, 4 * (i + 1)));
  writeFileSync(args[3], b);
} else {
  console.error("usage: gemma-ref.ts prompts MODEL OUT.json | gen MODEL PROMPTS.json NAME N [--json]"); process.exit(1);
}

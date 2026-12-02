// site-build.ts: writes the project page (docs/index.html, served by GitHub Pages from /docs).
//   bun tools/site-build.ts
// One static page, no external requests: the photos and screenshots are copied from samples/ into
// docs/assets/, the program (samples/pong.c) is syntax-coloured here, and the prompt is
// tools/gemma-pong-prompt.txt verbatim. The layout is docs/style.css. The only script is the
// "Play it" section's (docs/play/, built by tools/play-build.ts); it loads the emulator and the
// ROM when Start is pressed, not before.
import { mkdirSync, copyFileSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const out = join(root, "docs"), assets = join(out, "assets");
mkdirSync(assets, { recursive: true });
const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const REPO = "https://github.com/epmatsw/n64-writes-pong";
// the page's public address: link previews need absolute URLs (the card is made by tools/og-build.ts)
const SITE = "https://epmatsw.github.io/n64-writes-pong/";
const TITLE = "A Nintendo 64 wrote its own game";
const DESC = "Gemma-4-E2B ran on a stock Nintendo 64 and wrote the C source of Pong in 16 hours. To our knowledge, the first N64 game written by an N64.";
const OG_ALT = "A Nintendo 64 wrote its own game. A photo of the TV reading DONE, SAVED TO SD CARD beside a frame of the Pong game it wrote. Gemma-4-E2B, stock N64, 16 hours, 1,094 tokens.";

const copy = (from: string, to: string) => { copyFileSync(join(root, from), join(assets, to)); return "assets/" + to; };
const photos = [
  ["samples/photos/1-prompt.jpg", "run-1-prompt.jpg", 675, "Reading the prompt", "Token 636 of 794. The console evaluates its own prompt, 12 tokens per pass over layers 0-14.",
    "TV screen with large text: PROMPT, 636/794, ETA 0.2H, DIV P0, then small boot log lines about the cache and a checkpoint line."],
  ["samples/photos/2-token-56.jpg", "run-2-first-code.jpg", 675, "First code", "2 hours 23 minutes in: 56 tokens, pass 15. The #defines appear.",
    "TV screen with large text: TOK 56, PASS 15, ETA about 17.3H, DIV P0, then the first lines of C: includes and defines for the paddle and ball sizes."],
  ["samples/photos/3-token-352.jpg", "run-3-mid.jpg", 675, "Overnight", "Token 352, pass 73: the player's paddle is being written.",
    "TV screen in a dark room with large text: TOK 352, PASS 73, ETA about 9.3H, DIV P0, then C code moving the player paddle with btn(DOWN)."],
  ["samples/photos/4-token-718.jpg", "run-4-late.jpg", 662, "Collisions", "Token 718, pass 136, checkpoint 20: the computer's paddle collision.",
    "TV screen with large text: TOK 718, PASS 136, ETA about 3.7H, DIV P0, then C code for the paddle collision on the right side."],
  ["samples/photos/5-done.jpg", "run-5-done.jpg", 675, "Done", "1,094 tokens, 209 passes, 16:00:30. The program is on the SD card.",
    "TV screen with large text: DONE, SAVED TO, SD CARD, DIV P0, then the last lines of the program and the line 1094 tok 209 pass 16:00:30."],
].map(([from, to, h, title, cap, alt]) => ({ src: copy(from as string, to as string), h, title: title as string, cap: cap as string, alt: alt as string }));
const shotAlt: Record<number, string> = {
  120: "Pong on a black screen: scores at the top left, a white paddle at each side and a small white ball.",
  400: "Pong: scores P1 0 and P2 3, the ball near the computer's paddle on the right.",
  700: "Pong, later in the same game: two paddles, the ball in flight and the scores at the top left.",
  1000: "Pong: scores P1 1 and P2 7.",
};
const shots = [120, 400, 700, 1000].map(n => ({ src: copy("samples/screenshots/pong-emulated-frame" + n + ".png", "pong-frame" + n + ".png"), n }));

// C syntax colouring, done at build time
const KW = new Set("int void if else while for return static const char unsigned long short float double struct enum break continue do switch case default sizeof".split(" "));
const API = new Set("init frame btn pressed btn2 pressed2 clear rect text num rnd".split(" "));
const CONST = new Set("UP DOWN LEFT RIGHT A B START BLACK WHITE RED GREEN BLUE YELLOW CYAN MAGENTA ORANGE GRAY NULL".split(" "));
function colourC(src: string) {
  const re = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("(?:[^"\\\n]|\\.)*")|(^[ \t]*#[^\n]*)|\b(\d+)\b|\b([A-Za-z_]\w*)\b/gm;
  let o = "", last = 0;
  for (const m of src.matchAll(re)) {
    o += esc(src.slice(last, m.index)); last = m.index! + m[0].length;
    const t = esc(m[0]);
    if (m[1]) o += '<span class="c">' + t + "</span>";
    else if (m[2]) o += '<span class="s">' + t + "</span>";
    else if (m[3]) o += '<span class="p">' + t + "</span>";
    else if (m[4]) o += '<span class="n">' + t + "</span>";
    else if (KW.has(m[5])) o += '<span class="k">' + t + "</span>";
    else if (API.has(m[5])) o += '<span class="a">' + t + "</span>";
    else if (CONST.has(m[5])) o += '<span class="n">' + t + "</span>";
    else o += t;
  }
  return o + esc(src.slice(last));
}
const pong = readFileSync(join(root, "samples/pong.c"), "utf8");
const prompt = readFileSync(join(root, "tools/gemma-pong-prompt.txt"), "utf8");
const promptHtml = esc(prompt).replace(/(&lt;\|turn&gt;|&lt;turn\|&gt;)/g, '<span class="tk">$1</span>');

const facts: [string, string][] = [
  ["16:00:30", "on the console's clock"], ["1,094", "tokens written"], ["209", "passes over 2 GB of weights"],
  ["5.23", "tokens per pass"], ["29", "checkpoints, 0 SD errors"], ["8 MB", "of RAM"],
];
type Kind = "MEASURED" | "EMULATED" | "ESTIMATED";
const perf: [string, string, Kind, string][] = [
  ["Whole run: 794-token prompt + 1,094 tokens", "16:00:30", "MEASURED", "console clock, in the output file"],
  ["Tokens per generation pass", "5.23", "MEASURED", "1,094 / 209"],
  ["Generation pass", "246-249 s", "MEASURED", "read off the elapsed time and pass counter in photos of the screen"],
  ["Prompt pass (12 tokens, layers 0-14)", "at most about 70 s", "MEASURED", "from photos of the screen"],
  ["Per generated token, whole run", "about 53 s", "ESTIMATED", "16:00:30 / 1,094"],
  ["Read from the SD card over the run", "about 423 GiB", "ESTIMATED", "209 x 1,891.6 MiB + 67 x 571 MiB"],
  ["Cartridge bus, fast timing", "14.7 MB/s (5.25 standard)", "MEASURED", "by the sweep ROM on a real console and SummerCart64, not during this run"],
  ["SD card to cart SDRAM", "22.3 MiB/s", "MEASURED", "by a read test on a real SummerCart64, not during this run"],
  ["Generation pass, no drafts", "224 s", "EMULATED", "gopher64 with a timing model fitted to the hardware"],
  ["Generation pass, 11 drafts", "260 s", "EMULATED", "the same model"],
  ["Prompt pass, 12 tokens", "88-91 s", "EMULATED", "about a quarter slower than the console"],
];
const tricks: [string, string][] = [
  ["Fixed-point matmul on the RSP", "The weights are llama.cpp's Q8_0, kept exactly: int8 in groups of 32 with a 16-bit float scale. The RSP's 8 lanes of 16-bit multiply-accumulate sum each group exactly in 48-bit accumulators and apply both scales as fixed-point factors. The whole microcode is 2,968 bytes of the RSP's 4,096."],
  ["Attention on the RSP too", "Scores are int8 dot products of the query with cached keys; the weighted sum of 4-bit values is an exact integer sum. Only the softmax stays on the CPU."],
  ["A weight stream that never stops", "SD reads fill a 16 MB ring in cart SDRAM ahead of the bus; bus DMAs fill three 48 KB stage buffers ahead of the RSP. The card, the bus and the RSP work at the same time instead of taking turns."],
  ["SD commands from the bus interrupt", "The cartridge's command registers share the bus with the weight DMAs, so each step of an SD read is issued in the interrupt between two DMAs. The queue never pauses."],
  ["Fast cartridge-bus timing", "LAT 04, PWD 05, PGS F, RLS 1: 14.7 MB/s against 5.25 at a ROM's standard timings, one step of margin below the fastest setting that read cleanly. Only DMA reads run fast."],
  ["Draft and verify", "A pass over 2 GB costs about four minutes however many positions it carries. Gemma's own 4-layer MTP drafter guesses up to 11 tokens ahead and one pass checks them all; a draft is kept only if it is the token the model samples anyway."],
  ["Batch slots borrowed from the cache", "The last 11 segments of the KV cache live in the batch buffers. Drafts per pass fall from 11 to 0 as the cache fills and takes the memory back: 2,112 positions instead of 1,584."],
  ["K8/V4 cache, Hadamard-rotated", "Keys at 8 bits and values at 4, after the Walsh-Hadamard rotation llama.cpp uses so that 4-bit values lose little. 416 bytes per position in a local layer, 832 in a global one."],
  ["A local window of 384", "Instead of the model's 512 for the 28 sliding-window layers, leaving more of the 8 MB for the positions the global layers must keep."],
  ["A 2,436-token vocabulary", "Gemma's output head is 262,144 rows, about 400 MB more per pass. The exporter keeps the rows C programs for this API use. See the limits."],
  ["A prelude that keeps programs short", "game.h: init, frame, btn, rect, text, num, clear and ten colours. Plumbing only, no game rules. A whole game is about 1,000 tokens."],
  ["Checkpoints every 30 minutes", "The KV cache and run state (7.1 MB) go to one of two slots on the SD card, header last, then are read back and compared. After a power loss the same ROM resumes."],
  ["A divergence alarm", "The ROM carries a PC run's hash of every prompt pass and token and shows whether its own match. The table is compared, never used."],
  ["A bit-exact PC build", "The same C file builds for a PC with the console C library's float math and the RSP's integers in C. In the emulator the two agree bit for bit, which is how everything above was tested first."],
];
const limits: [string, string][] = [
  ["The console's arithmetic was not bit-identical to the PC's.", "The alarm showed DIV P0: the first prompt pass already differed from the PC build and the emulator, and none of the 974 hashes matched. The cause is not known yet. The output is still a coherent program that compiles and passes the judge."],
  ["The program is not the one predicted.", "The same seed on the PC build gives a different, 907-token program."],
  ["The seed was chosen in advance.", "Seed 10 was picked from PC runs. This is one run of one seed, not a success rate."],
  ["The vocabulary is masked.", "The model can only emit 2,436 of its 262,144 tokens: those seen in a corpus of game.h programs written by language models on a PC during development, plus every printable ASCII character."],
  ["The prompt does a lot.", "It gives the API, a complete worked example and a design for Pong. The model wrote the code; it did not design the game."],
  ["The console wrote the source, not the ROM.", "game.h is part of the repository and the program was compiled on a PC."],
  ["The bus timing is specific to this hardware.", "It was found by sweeping one console and one cartridge."],
];
const tag = (k: Kind) => '<span class="tag ' + (k === "MEASURED" ? "m" : k === "EMULATED" ? "e" : "s") + '">' + k + "</span>";

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${TITLE}</title>
<meta name="description" content="${esc(DESC)}">
<link rel="canonical" href="${SITE}">
<meta name="theme-color" content="#1b1570">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="icon" href="favicon.png" type="image/png" sizes="32x32">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<meta property="og:type" content="website">
<meta property="og:site_name" content="n64-llm">
<meta property="og:title" content="${TITLE}">
<meta property="og:description" content="${esc(DESC)}">
<meta property="og:url" content="${SITE}">
<meta property="og:image" content="${SITE}assets/og.png">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${esc(OG_ALT)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${TITLE}">
<meta name="twitter:description" content="${esc(DESC)}">
<meta name="twitter:image" content="${SITE}assets/og.png">
<meta name="twitter:image:alt" content="${esc(OG_ALT)}">
<link rel="stylesheet" href="style.css">
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="hero">
  <div class="wrap">
    <p class="kicker"><span class="dot r"></span><span class="dot g"></span><span class="dot b"></span><span class="dot y"></span> n64-llm</p>
    <h1>A Nintendo 64 wrote this&nbsp;game.</h1>
    <p class="lede">Gemma-4-E2B, all 35 layers, ran on a stock Nintendo 64 with an Expansion Pak and a flash cartridge. Untethered, in 16 hours, it wrote the C source of Pong. To our knowledge it is the first N64 game written by an N64.</p>
    <p class="cta"><a class="btn" href="${REPO}">Source and build instructions</a> <a class="btn ghost" href="#program">Read the program</a></p>
    <div class="heroimgs">
      <figure><img src="${photos[4].src}" width="1200" height="675" alt="${esc(photos[4].alt)}"><figcaption>The TV at the end of the run</figcaption></figure>
      <figure><img class="px" src="${shots[1].src}" width="640" height="480" alt="${esc(shotAlt[400])}"><figcaption>The game it wrote (emulator screenshot)</figcaption></figure>
    </div>
  </div>
</header>
<nav aria-label="Sections"><div class="wrap"><a href="#run">The run</a><a href="#game">The game</a><a href="#play">Play</a><a href="#program">The program</a><a href="#prompt">The prompt</a><a href="#how">How</a><a href="#tricks">Tricks</a><a href="#perf">Performance</a><a href="#limits">Limits</a><a href="#build">Build</a></div></nav>
<main id="main">
<section class="wrap" aria-label="Key numbers">
  <dl class="facts">${facts.map(([v, l]) => `<div><dt>${esc(l)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
</section>

<section id="run" class="wrap">
  <h2>The run</h2>
  <p>An NTSC Nintendo 64, an Expansion Pak and a SummerCart64 with a microSD card. No PC attached: the ROM read the model from the card and wrote its output back to it. These are phone photos of the TV, straightened and cropped to the screen; small black boxes cover things that stood in front of it. The red <code>DIV P0</code> is the divergence alarm; see <a href="#limits">the limits</a>.</p>
  <ol class="timeline">
${photos.map(p => `    <li><figure><img src="${p.src}" loading="lazy" width="1200" height="${p.h}" alt="${esc(p.alt)}"><figcaption><strong>${esc(p.title)}.</strong> ${esc(p.cap)}</figcaption></figure></li>`).join("\n")}
  </ol>
</section>

<section id="game" class="wrap">
  <h2>The game</h2>
  <p>Emulator screenshots (gopher64) of the program the console wrote, taken from the ROM's own framebuffer and scaled 2x. Nobody is holding the controller, so the left paddle stays put while the computer's paddle follows the ball. The 147 KB ROM is in the repository.</p>
  <div class="shots">
${shots.map(s => `    <figure><img class="px" src="${s.src}" loading="lazy" width="640" height="480" alt="${esc(shotAlt[s.n])}"><figcaption>Frame ${s.n}</figcaption></figure>`).join("\n")}
  </div>
  <p class="note">A photo of the game on the real console will be added here.</p>
</section>

<section id="play" class="wrap">
  <h2>Play it</h2>
  <link rel="stylesheet" href="play/play.css">
  <p>This is the ROM itself, the same 147 KB file as in the repository, running in your browser. The emulator is <a href="https://github.com/hulkholden/n64js">n64js</a>, a Nintendo 64 emulator written in JavaScript, with three small additions the ROM needs (<a href="${REPO}/blob/main/docs/play/README.md">listed here</a>). Nothing is downloaded until you press Start: then the emulator and the ROM, about 580 KB, from this site only. The game has no sound, no title screen and no end: you are the left paddle and the score just keeps counting.</p>
  <div class="player" id="player" data-state="idle">
    <div class="screen">
      <canvas width="320" height="240" tabindex="0" role="application" aria-label="Pong, running in an emulator. Arrow Up and Arrow Down move the left paddle."></canvas>
      <div class="overlay"><button type="button" class="start">Start the game</button><p></p></div>
    </div>
    <div class="pad">
      <button type="button" class="hold" data-button="UP" aria-label="Up: hold to move the paddle up" disabled>&#9650; Up</button>
      <button type="button" class="hold" data-button="DOWN" aria-label="Down: hold to move the paddle down" disabled>&#9660; Down</button>
      <button type="button" class="pause ghost" aria-pressed="false" disabled>Pause</button>
      <button type="button" class="reset ghost" disabled>Reset</button>
    </div>
    <p class="status" role="status" aria-live="polite"></p>
  </div>
  <p class="keys"><kbd>&uarr;</kbd> <kbd>&darr;</kbd> or <kbd>W</kbd> <kbd>S</kbd> are the D-pad (click the game first), <kbd>P</kbd> pauses. A gamepad's D-pad or left stick works too, and the Up and Down buttons are for touch screens.</p>
  <noscript><p class="note">Playing in the browser needs JavaScript. The screenshots above show the same game.</p></noscript>
  <script type="module" src="play/play.js"></script>
</section>

<section id="program" class="wrap">
  <h2>The program</h2>
  <p>2,666 bytes, exactly as the console wrote it. The first line is the end of the prompt; everything after it is the model's. An automated judge runs it against scripted controllers and looks only at what it draws: it compiles, runs, has a ball that bounces, a paddle that follows UP and DOWN, a paddle that moves by itself, scores that go up, and a tracking player returns the ball.</p>
  <pre class="code" tabindex="0" aria-label="pong.c, the generated C program"><code>${colourC(pong)}</code></pre>
</section>

<section id="prompt" class="wrap">
  <h2>The prompt</h2>
  <p>The exact prompt, byte for byte: 794 tokens with the <code>&lt;bos&gt;</code> token the tokenizer puts in front. <code>&lt;|turn&gt;</code> and <code>&lt;turn|&gt;</code> are Gemma's turn-marker tokens, shown as their literal text. It ends with a newline after <code>#include "game.h"</code>, so the model continues a C file whose first line is given.</p>
  <pre class="code prompt" tabindex="0" aria-label="The prompt given to the model"><code>${promptHtml}</code></pre>
  <p>Sampling: seed 10, temperature 0.7, top-k 40, top-p 0.9, min-p 0.05, over a vocabulary of 2,436 tokens.</p>
</section>

<section id="how" class="wrap">
  <h2>How it fits</h2>
  <div class="cols">
    <div><h3>The machine</h3><ul>
      <li><strong>CPU</strong> VR4300, 93.75 MHz</li>
      <li><strong>RSP</strong> 62.5 MHz, 8 lanes of 16-bit SIMD, 4 KB of code and 4 KB of data memory</li>
      <li><strong>RAM</strong> 8 MB with the Expansion Pak</li>
      <li><strong>Cartridge</strong> SummerCart64: 64 MB of SDRAM and a microSD slot</li></ul></div>
    <div><h3>The model</h3><ul>
      <li>Gemma-4-E2B-it, 35 layers of width 1,536</li>
      <li>2.0 GB at 8 bits per weight: 250 times the console's RAM</li>
      <li>Every pass reads the weights from the SD card again</li>
      <li>The prompt is evaluated on the console too</li></ul></div>
  </div>
  <p class="path" role="img" aria-label="Data path: microSD at 22.3 mebibytes per second into a 16 megabyte ring in cart SDRAM, then over the cartridge bus at 14.7 megabytes per second into three 48 kilobyte buffers in RDRAM, then into the RSP's 4 kilobytes of data memory.">
    <span>microSD</span><i>22.3 MiB/s</i><span>16 MB ring<br>cart SDRAM</span><i>14.7 MB/s</i><span>3 x 48 KB<br>RDRAM</span><i>RSP DMA</i><span>4 KB<br>DMEM</span></p>
  <p><strong>The rule:</strong> all working memory (activations, the 7.1 MB KV cache, scratch, the framebuffer) is in the console's own 8 MB. Cart SDRAM holds only read-only data from the card and, for a moment, the staging copy of a checkpoint. The cartridge is storage, not extra RAM.</p>
</section>

<section id="tricks" class="wrap">
  <h2>Tricks</h2>
  <ul class="cards">
${tricks.map(([t, d]) => `    <li><h3>${esc(t)}</h3><p>${esc(d)}</p></li>`).join("\n")}
  </ul>
</section>

<section id="perf" class="wrap">
  <h2>Performance</h2>
  <p>Every number is labelled: ${tag("MEASURED")} on the console, ${tag("EMULATED")} in gopher64 with a timing model fitted to the hardware, or ${tag("ESTIMATED")} by the arithmetic shown.</p>
  <div class="tablewrap" tabindex="0" role="region" aria-label="Performance table">
  <table>
    <thead><tr><th scope="col">What</th><th scope="col">Value</th><th scope="col">Kind</th><th scope="col">How</th></tr></thead>
    <tbody>
${perf.map(([w, v, k, h]) => `      <tr><th scope="row">${esc(w)}</th><td>${esc(v)}</td><td>${tag(k)}</td><td>${esc(h)}</td></tr>`).join("\n")}
    </tbody>
  </table>
  </div>
</section>

<section id="limits" class="wrap">
  <h2>Honest limits</h2>
  <ul class="limits">
${limits.map(([t, d]) => `    <li><strong>${esc(t)}</strong> ${esc(d)}</li>`).join("\n")}
  </ul>
</section>

<section id="build" class="wrap">
  <h2>Build it</h2>
  <p>The <a href="${REPO}#build-and-run">README</a> has the exact commands: export the weights from the GGUF, build the ROM (it reproduces the one that ran, hash for hash), copy four files to an SD card, run it, and build the game from what the console wrote. <a href="${REPO}/blob/main/docs/engine.md">docs/engine.md</a> has the forward pass, the memory map and the RSP kernels' integer arithmetic.</p>
</section>
</main>
<footer><div class="wrap"><p>Built on <a href="https://github.com/DragonMinded/libdragon">libdragon</a>, tested in <a href="https://github.com/gopher64/gopher64">gopher64</a>, run on a <a href="https://summercart64.dev">SummerCart64</a>. Gemma is Google's; its weights are not in the repository. Not affiliated with Nintendo or Google.</p></div></footer>
</body>
</html>
`;
writeFileSync(join(out, "index.html"), html);
writeFileSync(join(out, ".nojekyll"), "");
console.log("wrote docs/index.html (" + html.length + " bytes), " + (photos.length + shots.length) + " images");

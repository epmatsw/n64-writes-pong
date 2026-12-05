// play-build.ts: builds the in-browser player's files under docs/play/.
//   bun tools/play-build.ts
// It fetches n64js (https://github.com/hulkholden/n64js, MIT) at a pinned commit, applies
// tools/play/n64js-v1.0.6.patch, bundles it with the entry point tools/play/core.js into
// docs/play/n64js-core.js with n64js's notices in its leading comment, copies the ROM
// (samples/pong.z64, unchanged), n64js's licence and the ROM's library notices next to it, and writes docs/play/README.md with where each file came from and its SHA-256.
// The page part (docs/play/play.js, docs/play/play.css) is hand-written and is not generated.
import { $ } from "bun";
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const N64JS_REPO = "https://github.com/hulkholden/n64js";
const N64JS_TAG = "v1.0.6";
const N64JS_COMMIT = "3904447f4a91e672a75f439f1577587d26b7bcf4";

const root = resolve(import.meta.dir, "..");
const out = join(root, "docs", "play");
const work = join(root, "build", "play");
const src = join(work, "n64js");
const patch = join(root, "tools", "play", "n64js-" + N64JS_TAG + ".patch");
mkdirSync(out, { recursive: true });
mkdirSync(work, { recursive: true });

const sha256 = (path: string) => new Bun.CryptoHasher("sha256").update(readFileSync(path)).digest("hex");

rmSync(src, { recursive: true, force: true });
await $`git -c advice.detachedHead=false clone --quiet --depth 1 --branch ${N64JS_TAG} ${N64JS_REPO}.git ${src}`;
const head = (await $`git -C ${src} rev-parse HEAD`.text()).trim();
if (head !== N64JS_COMMIT) throw new Error("n64js " + N64JS_TAG + " is " + head + ", expected " + N64JS_COMMIT);
await $`git -C ${src} apply ${patch}`;
copyFileSync(join(root, "tools", "play", "core.js"), join(src, "pong-core.js"));

// n64js's debug panels import lil-gui and stats.js at module level. The player has no such
// panels, so both are replaced with an inert stand-in and no npm package is installed or bundled.
const built = join(work, "n64js-core.js");
const stub = "const p = new Proxy(function () {}, { get: () => p, apply: () => p, construct: () => p }); export default p; export const GUI = p;";
const res = await Bun.build({
  entrypoints: [join(src, "pong-core.js")], minify: true, format: "esm", target: "browser",
  define: { __BUILD_VERSION__: JSON.stringify(N64JS_TAG) },
  plugins: [{ name: "no-debug-ui", setup(b) {
    b.onResolve({ filter: /^(lil-gui|stats\.js)$/ }, a => ({ path: a.path, namespace: "stub" }));
    b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({ contents: stub, loader: "js" }));
  } }],
});
if (!res.success) throw new AggregateError(res.logs, "bundling n64js failed");
writeFileSync(built, await res.outputs[0].text());
// The minifier drops comments, so the notices of code that n64js itself includes go in the licence
// file: the leading comment of src/rsp/rsp_recip.js (tables derived from ares, ISC, and
// n64-systemtest, MIT), which is part of the bundle.
const recip = readFileSync(join(src, "src", "rsp", "rsp_recip.js"), "utf8").split("\n");
const first = recip.findIndex(l => l.startsWith("//"));
const notice = recip.slice(first, recip.findIndex((l, i) => i > first && !l.startsWith("//"))).map(l => l.replace(/^\/\/ ?/, "")).join("\n").trim();
if (!/ares team/.test(notice) || !/lemmy-64/.test(notice)) throw new Error("rsp_recip.js notice not found");
const licence = readFileSync(join(src, "LICENSE"), "utf8").trimEnd() +
  "\n\n----\nn64js includes the following (src/rsp/rsp_recip.js):\n\n" + notice + "\n";
writeFileSync(join(out, "LICENSE-n64js.txt"), licence);
// The same notices also travel inside the bundle, so a copy of n64js-core.js on its own still carries them.
if (licence.includes("*/")) throw new Error("licence text would end the banner comment");
const banner = "/*! n64js " + N64JS_TAG + " (" + N64JS_REPO + ", commit " + N64JS_COMMIT + ") with the changes in tools/play/n64js-" + N64JS_TAG + ".patch.\n" +
  "Copyright (C) 2012 Paul Holden. MIT licence. The full notices follow; they are also in LICENSE-n64js.txt in this folder.\n\n" + licence + "*/\n";
writeFileSync(join(out, "n64js-core.js"), banner + readFileSync(built, "utf8"));
copyFileSync(join(root, "samples", "pong.z64"), join(out, "pong.z64"));
// The ROM is a binary, so the notices of the libraries linked into it (newlib; libdragon and FatFs
// are named there too) ship as a file next to it. The list was made from the ROM's linker map.
copyFileSync(join(root, "tools", "play", "pong-rom-notices.txt"), join(out, "LICENSE-pong-rom.txt"));

const rom = sha256(join(out, "pong.z64"));
if (rom !== sha256(join(root, "samples", "pong.z64"))) throw new Error("ROM copy differs");
const gz = (path: string) => Bun.gzipSync(readFileSync(path), { level: 9 }).length;
const rows = [
  ["n64js-core.js", "built by `tools/play-build.ts`: n64js " + N64JS_TAG + " + `tools/play/n64js-" + N64JS_TAG + ".patch` + `tools/play/core.js`, bundled and minified with Bun " + Bun.version, "MIT"],
  ["LICENSE-n64js.txt", "n64js `LICENSE`, followed by the notices in n64js's `src/rsp/rsp_recip.js` (ares, ISC; n64-systemtest, MIT); the same text is in the leading comment of `n64js-core.js`", "MIT, ISC"],
  ["pong.z64", "copy of `samples/pong.z64`, unchanged: the ROM built from the program the console wrote", "the game: public domain; linked libraries: see `LICENSE-pong-rom.txt`"],
  ["LICENSE-pong-rom.txt", "copy of `tools/play/pong-rom-notices.txt`: the notices of the libraries linked into the ROM (newlib's BSD-style notices; libdragon, Unlicense; FatFs)", "BSD-style and others, as listed"],
  ["play.js", "written for this page", "public domain"],
  ["play.css", "written for this page", "public domain"],
].filter(([f]) => existsSync(join(out, f)));
const readme = `# docs/play: the game in the browser

The "Play it" section of the project page runs \`pong.z64\`, the unmodified ROM, in
[n64js](${N64JS_REPO}), a Nintendo 64 emulator written in JavaScript by Paul Holden. It is not
WebAssembly: n64js recompiles MIPS code to JavaScript at run time. Nothing in this folder is loaded
until the visitor presses Start, and nothing is fetched from any other site.

n64js is MIT-licensed and includes reciprocal tables derived from ares (ISC) and n64-systemtest
(MIT); all three notices are in [LICENSE-n64js.txt](LICENSE-n64js.txt) and in the leading comment of
\`n64js-core.js\`. The ROM is linked against the newlib C library, whose notices are in
[LICENSE-pong-rom.txt](LICENSE-pong-rom.txt). Everything else here is public domain like the rest of
the repository.

## Files

| File | Bytes | gzip -9 | SHA-256 | Source | Licence |
| --- | ---: | ---: | --- | --- | --- |
${rows.map(([f, s, l]) => "| \`" + f + "\` | " + readFileSync(join(out, f)).length + " | " + gz(join(out, f)) + " | \`" + sha256(join(out, f)) + "\` | " + s + " | " + l + " |").join("\n")}

n64js: tag \`${N64JS_TAG}\`, commit \`${N64JS_COMMIT}\`.

## What is used and what is changed

Only n64js's machine is used (CPU with its recompiler, memory map, the RCP's interfaces, the
joybus). Its page, debugger and WebGL renderer are not: the game draws every pixel with the CPU, so
\`tools/play/core.js\` copies the 320x240 16-bit framebuffer that the Video Interface points at
straight to a 2D canvas. There is no sound because the game makes none.

n64js ${N64JS_TAG} does not run this ROM as it is. libdragon checks for three things a real console
does and stops if they are missing. The patch (37 added lines) adds them:

1. **64-bit XKPHYS addresses.** libdragon reads the cartridge through
   \`0x9000_0000_1xxx_xxxx\`. n64js keeps only the low 32 bits of an address, which turns the read
   into a TLB miss. The patch maps that one window onto KSEG1.
2. **MI repeat mode.** libdragon clears memory by arming the MIPS Interface to repeat the next
   RDRAM write, and tests for it at start-up ("Your emulator is not accurate enough to run this
   ROM"). The patch implements the repeated write.
3. **A read just past the last PI register** (by libdragon's entropy collector) stopped the
   emulator. It now reads as 0.

## Rebuild

    bun tools/play-build.ts

It needs git, Bun and network access to github.com.
`;
writeFileSync(join(out, "README.md"), readme);
for (const [f] of rows) console.log(f.padEnd(20), String(readFileSync(join(out, f)).length).padStart(8), sha256(join(out, f)));

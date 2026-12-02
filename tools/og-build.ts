// og-build.ts: renders the link-preview card (docs/assets/og.png, 1200x630) and the PNG icons
// (docs/favicon.png, docs/apple-touch-icon.png) with headless Chrome, from an HTML card that uses
// the page's colours, the photo of the finished run and a frame of the game. No external requests.
//   bun tools/og-build.ts          then  bun tools/site-build.ts
// $CHROME picks the browser binary; ffmpeg reduces the card to a 256-colour PNG without metadata.
import { mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const work = join(root, "build/og"), docs = join(root, "docs");
mkdirSync(work, { recursive: true });
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
if (!existsSync(chrome)) { console.error("no Chrome at " + chrome + " (set CHROME)"); process.exit(1); }
const shot = async (html: string, w: number, h: number, png: string) => {
  const page = join(work, "page.html");
  writeFileSync(page, html);
  await Bun.$`${chrome} --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --user-data-dir=${join(work, "profile")} --window-size=${w},${h} --screenshot=${png} file://${page}`.quiet();
};
const a = (f: string) => "file://" + join(docs, "assets", f);
const mono = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';

const card = `<!doctype html><html><head><meta charset="utf-8"><style>
* { box-sizing: border-box; margin: 0; }
body { width: 1200px; height: 630px; background: #1b1570; color: #eef0ff; font-family: ${mono}; overflow: hidden; position: relative; }
.bar { position: absolute; left: 0; right: 0; height: 14px; background: linear-gradient(90deg, #ff5a5f 0 25%, #4ade80 0 50%, #7aa2ff 0 75%, #ffd23f 0); }
.bar.t { top: 0; } .bar.b { bottom: 0; }
.in { position: absolute; left: 0; right: 0; top: 52px; text-align: center; }
h1 { font-size: 54px; line-height: 1.06; font-weight: 800; letter-spacing: -1.5px; color: #ffd23f; text-shadow: 5px 5px 0 #000; }
.pics { display: flex; justify-content: center; gap: 22px; margin-top: 28px; }
.pics img { height: 292px; border: 4px solid #000; background: #000; display: block; }
.pics img.px { image-rendering: pixelated; }
.facts { margin-top: 26px; font-size: 27px; font-weight: 700; color: #fff; }
.facts b { color: #4ade80; }
.facts i { font-style: normal; color: #7aa2ff; padding: 0 8px; }
</style></head><body>
<div class="bar t"></div>
<div class="in">
  <h1>A Nintendo 64<br>wrote its own game.</h1>
  <div class="pics"><img src="${a("run-5-done.jpg")}" alt=""><img class="px" src="${a("pong-frame400.png")}" alt=""></div>
  <p class="facts">Gemma-4-E2B <i>/</i> stock N64 <i>/</i> <b>16 hours</b> <i>/</i> <b>1,094 tokens</b></p>
</div>
<div class="bar b"></div>
</body></html>`;
const raw = join(work, "og-raw.png"), out = join(docs, "assets/og.png");
await shot(card, 1200, 630, raw);
// 256 colours, no metadata: a photo in a PNG is otherwise several hundred KB
await Bun.$`ffmpeg -y -loglevel error -i ${raw} -vf "split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a" -map_metadata -1 -frames:v 1 -update 1 ${out}`;

const svg = await Bun.file(join(docs, "favicon.svg")).text();
const icon = (px: number) => `<!doctype html><html><head><style>* { margin: 0; } body { width: ${px}px; height: ${px}px; overflow: hidden; } svg { width: ${px}px; height: ${px}px; display: block; }</style></head><body>${svg}</body></html>`;
const big = join(work, "icon-512.png");
await shot(icon(512), 512, 512, big); // Chrome will not open a window narrower than 500 px
for (const [px, name] of [[32, "favicon.png"], [180, "apple-touch-icon.png"]] as const)
  await Bun.$`ffmpeg -y -loglevel error -i ${big} -vf scale=${px}:${px}:flags=neighbor -map_metadata -1 -frames:v 1 -update 1 ${join(docs, name)}`;
for (const f of [out, join(docs, "favicon.png"), join(docs, "apple-touch-icon.png")]) console.log(f.slice(root.length + 1) + ": " + Bun.file(f).size + " bytes");

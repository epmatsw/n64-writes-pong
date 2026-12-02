// game-build.ts: build a generated program (C against src/game/game.h) into an N64 ROM with libdragon,
// and optionally boot it in the emulator until it reaches its frame loop.
//
//   bun tools/game-build.ts FILE.c [--out DIR] [--run SECS]
//   DIR (default build/game/NAME) gets main.c, game.h, a Makefile and NAME.z64.
//   --run boots the ROM headless in bin/gopher64-llm ($GOPHER64 picks another binary) for SECS of
//   wall time and prints the last "[game] frame N" line game.h logs every 60 frames.
// exit codes: 0 ok, 3 compile error (the errors are printed), 4 the game did not reach its frame loop.
// The toolchain is $N64_INST, else <repo>/toolchain (scripts/build-sdk.sh).
import { spawn } from "bun";
import { mkdirSync, copyFileSync } from "node:fs";
import { join, resolve, basename } from "node:path";

const root = resolve(import.meta.dir, "..");
const args = Bun.argv.slice(2);
const opt = (k: string, d?: string) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const source = args.find(a => a.endsWith(".c"));
if (!source) { console.error("usage: bun tools/game-build.ts FILE.c [--out DIR] [--run SECS]"); process.exit(1); }
const name = basename(source).replace(/\.c$/, "");
const out = resolve(opt("--out", join(root, "build/game", name)) as string);
const toolchain = process.env.N64_INST ?? join(root, "toolchain");

mkdirSync(out, { recursive: true });
await Bun.write(join(out, "main.c"), await Bun.file(source).text());
copyFileSync(join(root, "src/game/game.h"), join(out, "game.h"));
// --wrap time: game.h answers time() with the tick counter (a console has no clock to ask)
await Bun.write(join(out, "Makefile"), `BUILD_DIR = build
include $(N64_INST)/include/n64.mk
N64_CFLAGS += -Wno-error 
N64_LDFLAGS += --wrap time
all: ${name}.z64
$(BUILD_DIR)/${name}.elf: $(BUILD_DIR)/main.o
${name}.z64: N64_ROM_TITLE = "${name} by N64"
`);
const env = { ...process.env, N64_INST: toolchain, PATH: `${toolchain}/bin:${process.env.PATH}` };
const mk = await Bun.$`rm -rf build && make 2>&1`.cwd(out).env(env).nothrow().quiet();
if (mk.exitCode !== 0) {
  const errs = mk.stdout.toString().replace(/\x1b\[[0-9;]*[mK]/g, "").split("\n").filter(l => /error|Error/.test(l));
  console.error("compile failed:\n" + errs.join("\n"));
  process.exit(3);
}
const rom = join(out, name + ".z64");
console.log("built " + rom + " (" + Bun.file(rom).size + " bytes)");

const secs = Number(opt("--run", "0"));
if (secs > 0) {
  const emu = process.env.GOPHER64 ?? join(root, "bin/gopher64-llm");
  const data = join(out, "emu-data");
  const p = spawn([emu, rom], { stdout: "pipe", stderr: "ignore", stdin: "ignore",
    env: { ...process.env, GOPHER64_HEADLESS: "1", GOPHER64_NO_SPEED_LIMIT: "1", GOPHER64_EXIT_WITH_PARENT: "1", GOPHER64_DATA_DIR: data } });
  const timer = setTimeout(() => p.kill(9), secs * 1000); // only the process started here is killed
  let last = "", buf = "";
  const dec = new TextDecoder();
  for await (const chunk of p.stdout) {
    buf += dec.decode(chunk, { stream: true });
    for (const m of buf.matchAll(/\[game\] frame (\d+)/g)) last = m[1];
    buf = buf.slice(buf.lastIndexOf("\n") + 1);
  }
  clearTimeout(timer);
  if (!last) { console.error("the game never reached its frame loop"); process.exit(4); }
  console.log("game ran: frame " + last);
}

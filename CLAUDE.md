Use `bin/agent-cli` first (`bin/agent-cli --help`): it builds the ROMs, boots them in gopher64 and runs the correctness gates (the N64 ROM against the host build of the same engine). Source in `tools/agent-cli` (Go, standard library only); build with `cd tools/agent-cli && go build -o ../../bin/agent-cli .`.

- The toolchain is `$N64_INST` (default `toolchain/`); the emulator is `bin/gopher64-llm` (`scripts/build-emu.sh`).
- Run one emulator at a time unless the machine is idle (`--jobs 1` is the default).
- `src/llm/gemma.c` builds for the N64 and for the host; the two are bit-exact. A change to its arithmetic must keep `gate gemmabitexact` passing.
- Code is C, MIPS assembly, TypeScript on Bun and Go. No Python.
- Never commit weights, GGUFs, SD images or anything under `build/`.

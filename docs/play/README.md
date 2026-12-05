# docs/play: the game in the browser

The "Play it" section of the project page runs `pong.z64`, the unmodified ROM, in
[n64js](https://github.com/hulkholden/n64js), a Nintendo 64 emulator written in JavaScript by Paul Holden. It is not
WebAssembly: n64js recompiles MIPS code to JavaScript at run time. Nothing in this folder is loaded
until the visitor presses Start, and nothing is fetched from any other site.

n64js is MIT-licensed and includes reciprocal tables derived from ares (ISC) and n64-systemtest
(MIT); all three notices are in [LICENSE-n64js.txt](LICENSE-n64js.txt) and in the leading comment of
`n64js-core.js`. The ROM is linked against the newlib C library, whose notices are in
[LICENSE-pong-rom.txt](LICENSE-pong-rom.txt). Everything else here is public domain like the rest of
the repository.

## Files

| File | Bytes | gzip -9 | SHA-256 | Source | Licence |
| --- | ---: | ---: | --- | --- | --- |
| `n64js-core.js` | 432008 | 122116 | `0560315873f0aba05d9398cffb81d16c9ab47da9aae6290ea2e717058d81580c` | built by `tools/play-build.ts`: n64js v1.0.6 + `tools/play/n64js-v1.0.6.patch` + `tools/play/core.js`, bundled and minified with Bun 1.4.5 | MIT |
| `LICENSE-n64js.txt` | 3193 | 1171 | `10fdc2f8e28d5a7bf8215f514be43a1533ac887452c49041d486b65e72e4e7bd` | n64js `LICENSE`, followed by the notices in n64js's `src/rsp/rsp_recip.js` (ares, ISC; n64-systemtest, MIT); the same text is in the leading comment of `n64js-core.js` | MIT, ISC |
| `pong.z64` | 147456 | 111018 | `2f4351d5bc976582e3364a52c13bc48b74bdf5a329b9af43cb9e83b665e316ff` | copy of `samples/pong.z64`, unchanged: the ROM built from the program the console wrote | the game: public domain; linked libraries: see `LICENSE-pong-rom.txt` |
| `LICENSE-pong-rom.txt` | 17866 | 3147 | `c25a16716735a8a517fe03c9340abf68cca36c24af051ff8144f71d05ccaead4` | copy of `tools/play/pong-rom-notices.txt`: the notices of the libraries linked into the ROM (newlib's BSD-style notices; libdragon, Unlicense; FatFs) | BSD-style and others, as listed |
| `play.js` | 7164 | 2712 | `d98930e3ffdbc726e2010853094aef103fd5a69cdebf03f4fe0fdafcf6e10d5d` | written for this page | public domain |
| `play.css` | 2518 | 969 | `942af86a3485e6803deb014998269e9b364368251c8d50d80d95dbbb44d3115a` | written for this page | public domain |

n64js: tag `v1.0.6`, commit `3904447f4a91e672a75f439f1577587d26b7bcf4`.

## What is used and what is changed

Only n64js's machine is used (CPU with its recompiler, memory map, the RCP's interfaces, the
joybus). Its page, debugger and WebGL renderer are not: the game draws every pixel with the CPU, so
`tools/play/core.js` copies the 320x240 16-bit framebuffer that the Video Interface points at
straight to a 2D canvas. There is no sound because the game makes none.

n64js v1.0.6 does not run this ROM as it is. libdragon checks for three things a real console
does and stops if they are missing. The patch (37 added lines) adds them:

1. **64-bit XKPHYS addresses.** libdragon reads the cartridge through
   `0x9000_0000_1xxx_xxxx`. n64js keeps only the low 32 bits of an address, which turns the read
   into a TLB miss. The patch maps that one window onto KSEG1.
2. **MI repeat mode.** libdragon clears memory by arming the MIPS Interface to repeat the next
   RDRAM write, and tests for it at start-up ("Your emulator is not accurate enough to run this
   ROM"). The patch implements the repeated write.
3. **A read just past the last PI register** (by libdragon's entropy collector) stopped the
   emulator. It now reads as 0.

## Rebuild

    bun tools/play-build.ts

It needs git, Bun and network access to github.com.

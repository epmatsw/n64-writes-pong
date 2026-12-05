# n64-llm: a Nintendo 64 writes its own game

A stock Nintendo 64 ran Google's Gemma-4-E2B language model, all 35 layers of it, and wrote the C
source of a Pong game: 1,094 tokens in 16 hours, untethered, with the result saved to the SD card of
its flash cartridge. That source compiles with [libdragon](https://github.com/DragonMinded/libdragon)
into a 147 KB ROM for the same console. As far as we know, this is the first Nintendo 64 game written
by a Nintendo 64.

| The console finishing the program | The program, running |
| --- | --- |
| ![TV screen: DONE, SAVED TO SD CARD, 1094 tok 209 pass 16:00:30](samples/photos/5-done.jpg) | ![Pong: two paddles, a ball, scores P1 0 and P2 3](samples/screenshots/pong-emulated-frame400.png) |
| Photo of the TV at the end of the run | Emulator screenshot of the generated game |

The red `DIV P0` on the console's screen is explained under [Honest limits](#honest-limits).
The same story as a page: <https://epmatsw.github.io/n64-writes-pong/>.

## What happened

The machine: an NTSC Nintendo 64 with the Expansion Pak (8 MB of RAM) and a
[SummerCart64](https://summercart64.dev) flash cartridge with a microSD card. No PC was attached
during the run: the ROM was opened from the cartridge's menu, read the model from the card, and
wrote its output back to the card.

| | |
| --- | --- |
| Model | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it), Q8_0 weights, 35 layers |
| Prompt | 794 tokens, evaluated on the console |
| Output | 1,094 tokens, ending at the model's own closing code fence |
| Passes over the weights | 67 for the prompt, 209 for the program (5.23 tokens per pass) |
| Time on the console's clock | 16:00:30, prompt, program and checkpoints included |
| Checkpoints to the SD card | 29, all read back correctly |
| SD card errors | 0 read retries, 0 timeouts, 0 write errors |
| KV cache used | 1,887 of 2,112 positions |

The file the console wrote is [samples/gemma-out.txt](samples/gemma-out.txt), unmodified. Its header:

```
n64-llm: Gemma-4-E2B on the Nintendo 64 (llmgemma.z64)
status: DONE (closed its code fence)
seed 10, generation, 1094 tokens generated, 209 passes, position 1887 of 2112, elapsed 16:00:30 (N64 clock)
host comparison: DIVERGED AT prompt position 0 (0 hashes match, 974 do not)
checkpoint 29 OK (0 bad), SD read retries 0, timeouts 0, write errors 0, bad output writes 0
```

### The prompt

This is the exact prompt, byte for byte ([tools/gemma-pong-prompt.txt](tools/gemma-pong-prompt.txt)).
`<|turn>` and `<turn|>` are Gemma's turn-marker tokens, shown here as their literal text; the
tokenizer puts one `<bos>` token in front, which is not shown. The text ends with a newline after
`#include "game.h"`, so the model continues a C file whose first line is given. Tokenized by
llama.cpp it is the 794 token ids in the ROM (`rom:/prompt.bin`).

````text
<|turn>system
You write Nintendo 64 games in C using "game.h": init() frame(fps) btn(B) pressed(B) clear(c) rect(x,y,w,h,c) num(x,y,value,c) text(x,y,"S",c) rnd(n) (one argument: a random number from 0 to n-1). Buttons: UP DOWN LEFT RIGHT A B START. Colours: BLACK WHITE RED GREEN BLUE YELLOW CYAN MAGENTA ORANGE GRAY. The screen is 320x240.<turn|>
<|turn>user
Write a demo: the d-pad moves a square, A adds to a score, START resets.<turn|>
<|turn>model
```c
#include "game.h"

int x;
int y;
int dots[8];
int score;

void reset(void) {
    x = 160;
    y = 120;
    score = 0;
    for (int i = 0; i < 8; i++) {
        dots[i] = rnd(300);
    }
}

void update(void) {
    if (btn(LEFT) && x > 0) {
        x -= 2;
    }
    if (btn(RIGHT) && x < 312) {
        x += 2;
    }
    if (btn(UP) && y > 16) {
        y -= 2;
    }
    if (btn(DOWN) && y < 232) {
        y += 2;
    }
    if (pressed(A)) {
        score++;
    }
    if (pressed(START)) {
        reset();
    }
}

void draw(void) {
    clear(BLACK);
    for (int i = 0; i < 8; i++) {
        rect(dots[i], i * 24 + 20, 4, 4, GRAY);
    }
    rect(x, y, 8, 8, GREEN);
    text(8, 4, "SCORE", WHITE);
    num(56, 4, score, YELLOW);
}

int main(void) {
    init();
    reset();
    while (1) {
        frame(30);
        update();
        draw();
    }
}
```<turn|>
<|turn>user
Write Pong. Paddles are 8 wide and 40 tall: the player's at x 8 with its top in py, the computer's at x 304 with its top in ay. The ball is 8x8 at bx, by with speed vx, vy; scores are p1 and p2. serve(): ball to the middle, vx 3 or -3 at random, vy from -2 to 2. update(): UP and DOWN move py by 4 inside the screen. The computer moves ay by 2 towards the ball. Add vx, vy to the ball. Flip vy at the top and the bottom of the screen. If the ball overlaps a paddle while moving towards it, flip vx. If the ball leaves on the left, p2 scores and serve(); on the right, p1 scores and serve(). draw(): black screen, both paddles and the ball as white rects, both scores at the top. main(): init(), paddles in the middle, serve(), then loop at 60 frames per second. Keep comments few and short.<turn|>
<|turn>model
```c
#include "game.h"
````

Sampling: seed 10, temperature 0.7, top-k 40, top-p 0.9, min-p 0.05 (llama.cpp's sampler order),
over a vocabulary of 2,436 tokens (see [Honest limits](#honest-limits)).

### The program

[samples/pong.c](samples/pong.c), 2,666 bytes, exactly as the console wrote it. The first line is
the end of the prompt; everything after it is the model's.

```c
#include "game.h"
#include <stdlib.h>
#include <time.h>

// Game constants
#define PADDLE_WIDTH 8
#define PADDLE_HEIGHT 40
#define BALL_SIZE 8
#define SCREEN_WIDTH 320
#define SCREEN_HEIGHT 240

// Game state variables
int p1_y, p2_y;
int ball_x, ball_y, ball_vx, ball_vy;
int p1_score, p2_score;

void serve(void) {
    ball_x = SCREEN_WIDTH / 2 - BALL_SIZE / 2;
    ball_y = SCREEN_HEIGHT / 2 - BALL_SIZE / 2;
    ball_vx = (rand() % 2 == 0) ? 3 : -3;
    ball_vy = (rand() % 5) - 2; // -2, -1, 0, 1, 2
}

void update(void) {
    // Player 1 movement (Up/Down)
    if (btn(UP)) {
        p1_y -= 4;
        if (p1_y < 0) p1_y = 0;
    }
    if (btn(DOWN)) {
        p1_y += 4;
        if (p1_y + PADDLE_HEIGHT > SCREEN_HEIGHT) p1_y = SCREEN_HEIGHT - PADDLE_HEIGHT;
    }

    // Computer movement (Paddle 2)
    // Simple AI: move towards the ball's y position
    if (p2_y + PADDLE_HEIGHT / 2 < ball_y) {
        p2_y += 2;
    } else if (p2_y + PADDLE_HEIGHT / 2 > ball_y) {
        p2_y -= 2;
    }

    // Ball movement
    ball_x += ball_vx;
    ball_y += ball_vy;

    // Wall collision (Top/Bottom)
    if (ball_y - BALL_SIZE / 2 < 0 || ball_y + BALL_SIZE / 2 > SCREEN_HEIGHT) {
        ball_vy *= -1;
    }

    // Paddle collision (Player 1 - Left side)
    if (ball_x - BALL_SIZE / 2 < 8 + PADDLE_WIDTH && ball_x - BALL_SIZE / 2 > 8) {
        if (ball_y + BALL_SIZE / 2 > p1_y && ball_y - BALL_SIZE / 2 < p1_y + PADDLE_HEIGHT) {
            ball_vx *= -1;
        }
    }

    // Paddle collision (Computer - Right side)
    if (ball_x + BALL_SIZE / 2 > 304 - PADDLE_WIDTH && ball_x + BALL_SIZE / 2 < 304) {
        if (ball_y + BALL_SIZE / 2 > p2_y && ball_y - BALL_SIZE / 2 < p2_y + PADDLE_HEIGHT) {
            ball_vx *= -1;
        }
    }

    // Scoring (Left/Right walls)
    if (ball_x < 0) {
        p2_score++;
        serve();
    } else if (ball_x > SCREEN_WIDTH) {
        p1_score++;
        serve();
    }
}

void draw(void) {
    clear(BLACK);

    // Draw Paddles (White)
    rect(8, p1_y, PADDLE_WIDTH, PADDLE_HEIGHT, WHITE); // Player 1
    rect(304, p2_y, PADDLE_WIDTH, PADDLE_HEIGHT, WHITE); // Computer

    // Draw Ball (White)
    rect(ball_x, ball_y, BALL_SIZE, BALL_SIZE, WHITE);

    // Draw Scores (Yellow)
    text(10, 10, "P1: ", WHITE);
    num(60, 10, p1_score, YELLOW);

    text(10, 30, "P2: ", WHITE);
    num(60, 30, p2_score, YELLOW);
}

int main(void) {
    init();
    srand(time(NULL));

    // Initial paddle positions
    p1_y = SCREEN_HEIGHT / 2 - PADDLE_HEIGHT / 2;
    p2_y = SCREEN_HEIGHT / 2 - PADDLE_HEIGHT / 2;

    serve();

    while (1) {
        frame(60);
        update();
        draw();
    }
}
```

An automated judge ([tools/gemma-judge.ts](tools/gemma-judge.ts)) runs the program on a PC against a
stand-in for `game.h` with scripted controllers and looks only at what it draws. The program passes
every check under all 5 of the judge's fixed clock values: it compiles, runs, has a ball that moves
on its own and bounces, a paddle that follows UP and DOWN, a second paddle that moves by itself,
scores that go up, and a player who tracks the ball returns it.

Built against the real [src/game/game.h](src/game/game.h) it is
[samples/pong.z64](samples/pong.z64) (147,456 bytes).

## Screenshots

### The run, on the TV

Phone photos of the TV, straightened and cropped to the screen; a few small black boxes at the edges
cover things that stood in front of it. The big lines are progress, an estimate of the time
left, and the divergence alarm; below them the model's output scrolls by as it is written.

| | |
| --- | --- |
| ![PROMPT 636/794](samples/photos/1-prompt.jpg) | ![TOK 56, PASS 15](samples/photos/2-token-56.jpg) |
| Evaluating the prompt, token 636 of 794 | 56 tokens in: the first `#define`s |
| ![TOK 352, PASS 73](samples/photos/3-token-352.jpg) | ![TOK 718, PASS 136](samples/photos/4-token-718.jpg) |
| Token 352: the player's paddle | Token 718: the computer's paddle collision |

![DONE, SAVED TO SD CARD](samples/photos/5-done.jpg)

Done: 1,094 tokens, 209 passes, 16:00:30.

### The game, in the emulator

Emulator screenshots (gopher64) of the program the console wrote, taken from the ROM's own
framebuffer and scaled 2x. Nobody is holding the controller, so the left paddle stays where it
started while the computer's paddle follows the ball.

| | |
| --- | --- |
| ![frame 120](samples/screenshots/pong-emulated-frame120.png) | ![frame 400](samples/screenshots/pong-emulated-frame400.png) |
| ![frame 700](samples/screenshots/pong-emulated-frame700.png) | ![frame 1000](samples/screenshots/pong-emulated-frame1000.png) |

### The game, in your browser

The [project page](https://epmatsw.github.io/n64-writes-pong/#play) runs `samples/pong.z64`, the
ROM itself and unchanged, in [n64js](https://github.com/hulkholden/n64js), a Nintendo 64 emulator
written in JavaScript. Arrow Up and Arrow Down are the D-pad. n64js v1.0.6 needs three small
additions before this libdragon ROM will start (64-bit XKPHYS addresses, MI repeat mode, one
unmapped PI read); [docs/play/README.md](docs/play/README.md) lists them, the files and their
hashes. `bun tools/play-build.ts` rebuilds the files and `bun tools/play-test.ts` plays the game
in headless Chrome and checks that the paddle follows the keys.

### The game, on the console

> **Placeholder:** a photo of `pong.z64` running on the real console goes here.

## How it works

### The machine

| | |
| --- | --- |
| CPU | NEC VR4300, 93.75 MHz, 64-bit MIPS with an FPU |
| RSP | the graphics and audio coprocessor: 62.5 MHz, 8 lanes of 16-bit SIMD, 4 KB of code memory and 4 KB of data memory |
| RAM | 8 MB of RDRAM with the Expansion Pak (4 MB without) |
| Cartridge bus (PI) | 16-bit, read by DMA; 5.25 MB/s at standard timings |
| SummerCart64 | 64 MB of SDRAM where a ROM would be, a microSD slot, and an FPGA that can copy SD sectors into that SDRAM by itself |

### The model

Gemma-4-E2B-it has 35 layers of width 1,536. At 8 bits per weight the file the console reads
([tools/gemma-export.ts](tools/gemma-export.ts)) is 2.0 GB: 250 times the console's RAM. So the
weights are never held: **every pass reads them from the SD card again**, 1,892 MiB for a pass that
generates and 571 MiB for a pass over prompt tokens (which needs layers 0-14 only).

### The data path

```
microSD ──(SummerCart64, 22.3 MiB/s)──> 16 MB ring in cart SDRAM ──(PI DMA, 14.7 MB/s)──> 3 x 48 KB stage buffers in RDRAM ──(RSP DMA)──> 4 KB DMEM
```

The cartridge's FPGA moves SD sectors into its SDRAM without the console touching the bytes. The
console pulls them over the cartridge bus into small stage buffers, and the RSP multiplies them
against the activations a few rows at a time. A weight stays in RDRAM only until it has been
multiplied.

### The memory rule

All working memory is in the console's own 8 MB: activations, the KV cache (7.1 MB of it), scratch,
the framebuffer. Cart SDRAM holds only read-only data from the card (28 MB of token rows and norms,
the 11 MB drafter, the weight ring) and, for a moment, the staging copy of a checkpoint on its way to
the card. The cartridge is storage, not extra RAM.

### The console does all of the inference

The prompt is evaluated on the console too (67 passes, roughly 1.3 of the 16 hours); nothing is
precomputed on a PC except the tokenization of the prompt and the format of the weight file.
[docs/engine.md](docs/engine.md) has the forward pass, the memory map and the exact integer
arithmetic.

## Tricks

Each of these is in the ROM that ran. File names point at where to read it.

- **Int8 weights with a scale per 32, multiplied in fixed point on the RSP** (`rsp_matmul.S`
  `MatmulSCmd`, `gemma.c` `gm_fix_x`/`gm_fix_w`). The weights are llama.cpp's Q8_0, kept exactly:
  int8 in groups of 32 with a 16-bit float scale. The RSP's 8x16-bit multiply-accumulate sums each
  group exactly in its 48-bit accumulators and applies both scales as 16-bit fixed-point factors, so
  the CPU only adds one number per row and 256 inputs. Converting scales on the VR4300 instead costs
  more time than the bus takes to deliver the weights once a pass carries several positions. The
  whole microcode is 2,968 bytes of the RSP's 4,096.
- **Attention on the RSP as well** (`AttnVCmd`). Scores are int8 dot products of the query with
  cached keys; the weighted sum of 4-bit values is an exact integer sum. Only the softmax stays on
  the CPU.
- **A weight stream that never stops** (`rspmm_gemma.c`, `gemma_n64.inc`). SD reads of 1 MB fill a
  16 MB ring in cart SDRAM ahead of the bus; PI DMAs fill three 48 KB stage buffers ahead of the RSP;
  the read-ahead runs across tensor and pass boundaries. The bus, the card and the RSP work at the
  same time instead of taking turns.
- **SD commands from the PI interrupt** (`sc64sd.h`). The cartridge's command registers share the
  bus with the weight DMAs. Each step of an SD read is issued in the interrupt between two DMAs, so
  the card is driven without ever pausing the DMA queue. Reads bypass the FAT layer: the file's
  sector runs are looked up once at boot.
- **Fast cartridge-bus timing** (`pifast.h`, `src/pitiming`). The PI's timing registers are set to
  LAT 04, PWD 05, PGS F, RLS 1: 14.7 MB/s against 5.25 MB/s at a ROM's standard timings, with one
  step of margin below the fastest setting that read cleanly on this cartridge. Only DMA reads run
  fast; every register access and every write runs at the boot timings. This suits a flash cart's
  SDRAM, not a mask ROM.
- **Draft and verify with Gemma's own MTP drafter** (`gemma.c`, `tools/gemma-mtp-export.ts`). A pass
  over 2 GB of weights costs about four minutes however many positions it carries, so a 4-layer
  drafter (11 MB, resident in cart SDRAM) guesses up to 11 tokens ahead and one pass checks them
  all. A draft is kept only if it equals the token the model samples at that position, so the output
  is what one token per pass would give. This run averaged 5.23 tokens per pass.
- **Batch slots borrowed from the cache's tail** (`kseg`, `gm_kcap`). Twelve positions per pass
  need twelve sets of activation buffers, and RAM spent on those is RAM the KV cache cannot use. The
  last 11 segments of the cache live in the batch slots' own buffers: drafts per pass fall from 11
  to 0 as the cache fills and takes the memory back. 2,112 positions fit instead of 1,584.
- **A K8/V4 cache with a Hadamard rotation** (`gemma.c` `fwht`). Keys are stored at 8 bits and
  values at 4, as llama.cpp's `-ctk q8_0 -ctv q4_0`, after the Walsh-Hadamard rotation llama.cpp
  applies so that 4-bit values lose little: 416 bytes per position in a local layer, 832 in a global
  one. Only 15 of the 35 layers own a cache; the other 20 share two of them (that is Gemma's design).
- **A local window of 384** instead of the model's 512 for the 28 sliding-window layers, which
  leaves more of the 8 MB for the positions the global layers must keep.
- **A 2,436-token vocabulary** (`tools/gemma4-vocab.json`). Gemma's output head is 262,144 rows;
  reading it would add about 400 MB to every pass. The exporter keeps only the rows for tokens that
  C programs for this API use, and the per-layer token inputs only for those tokens and the prompt's.
  Where the list comes from is under [Honest limits](#honest-limits).
- **Per-layer token inputs computed ahead** (`tools/gemma-export.ts`). Gemma adds a per-layer
  embedding of each token that depends on the token id alone, so the exporter stores it as one table
  row per kept token and a 13.8M-weight projection never reaches the console.
- **A prelude that keeps programs short** (`src/game/game.h`). `init`, `frame`, `btn`, `rect`,
  `text`, `num`, `clear` and ten colours: video and controller plumbing, no game state and no game
  rules. A whole game is then about 1,000 tokens, which fits in the cache after a 794-token prompt.
- **Checkpoints to the SD card every 30 minutes** (`gemma_ckpt.inc`). The whole KV cache and run
  state (7.1 MB) go to one of two slots in a preallocated file, header last, then are read back and
  compared. After a power loss the same ROM resumes from the newest slot that verifies (tested in
  the emulator by cutting a checkpoint in half). The program
  so far is written to a second preallocated file at every checkpoint.
- **A divergence alarm** (`rom:/hashes.bin`, `tools/gemma-hashes.ts`). The ROM carries a PC run's
  hash of every prompt pass and every token and shows on screen whether its own match. The table is
  only compared, never used.
- **A bit-exact PC build of the same source** (`make gemma-host`). `gemma.c` compiles for the
  console and for a PC, where it links the console C library's float math and computes the RSP's
  integers in C. In the emulator the ROM and the PC build agree bit for bit (`gate gemmabitexact`
  compares a hash of every logits row), which is how the tricks above were tested before 16 hours
  were spent on a run.

## Performance

MEASURED: on the console. EMULATED: gopher64 with a timing model fitted to the console and cartridge
(`--hw-timing`), measured during development. ESTIMATED: arithmetic on measured numbers, shown.

| | | |
| --- | --- | --- |
| Whole run: 794-token prompt + 1,094 tokens | 16:00:30 | MEASURED (console clock, in the output file) |
| Tokens per generation pass | 5.23 (1,094 / 209) | MEASURED |
| Generation pass | about 246-249 s | MEASURED, read off the elapsed time and pass counter in photos of the screen |
| Prompt pass (12 tokens, layers 0-14) | at most about 70 s | MEASURED, from photos of the screen |
| Per generated token, whole run | about 53 s | ESTIMATED (16:00:30 / 1,094) |
| Read from the SD card over the run | about 423 GiB | ESTIMATED (209 x 1,891.6 MiB + 67 x 571 MiB) |
| Cartridge bus, fast timing | 14.7 MB/s (5.25 at standard timings) | MEASURED by `src/pitiming` on a real console and SummerCart64, not during this run |
| SD card to cart SDRAM | 22.3 MiB/s | MEASURED by a read test on a real SummerCart64, not during this run |
| Generation pass, no drafts | 224 s | EMULATED |
| Generation pass, 11 drafts | 260 s | EMULATED |
| Prompt pass, 12 tokens | 88-91 s | EMULATED |

The emulator's timing model was pessimistic for this ROM: its prompt passes are about a quarter
slower than the console's.

## Honest limits

- **The console's arithmetic was not bit-identical to the PC's.** The divergence alarm showed
  `DIV P0`: the hash of the very first prompt pass already differed from the PC build and from the
  emulator, and none of the 974 hashes matched. The cause is not known yet. What the console
  computed was still a working language model: the program is coherent, compiles and passes the
  judge. But the bit-exactness that holds between the emulator and the PC build is not demonstrated
  on hardware. In the emulator, one flipped weight bit on the card gives the same signature (`gate
  gemmaalarm`), so the alarm by itself cannot tell a data error from an arithmetic difference.
- **The program is not the one predicted.** The same seed on the PC build gives
  [samples/pong-host-prediction.c](samples/pong-host-prediction.c) (907 tokens). The console's
  program parts from it on its fifth line.
- **The seed was chosen in advance.** Seed 10 was picked because the PC build's seed-10 program was
  short and passed the judge. Since the console diverged, that choice did not select the program
  above, but this is one run of one seed, not a success rate.
- **The vocabulary is masked.** The model can only emit 2,436 of its 262,144 tokens: every token
  that appeared in a corpus of `game.h` programs written by language models on a PC during
  development, plus every single printable ASCII character so that anything can still be spelled.
- **The prompt does a lot.** It gives the `game.h` API, a complete worked example program, and a
  design for Pong down to the paddle sizes and the order of the update rules. The model wrote the
  code; it did not design the game.
- **The console wrote the source, not the ROM.** `game.h` is part of this repository, not something
  the model wrote, and the program was compiled on a PC. The ROM has been run in the emulator.
- **The game is a first draft.** For one, `serve()` can pick a vertical speed of 0.
- **The bus timing is specific to this hardware.** It was found by sweeping one console and one
  cartridge.

## Prior work

A web search during this project for language models running on game consoles found an N64 project
with an 819K-parameter character model ([discussion](https://news.ycombinator.com/item?id=47105087))
and a PlayStation 2 project streaming a 10M-parameter model from CD
([discussion](https://news.ycombinator.com/item?id=47470405)). It found no console that had written
a game for itself. That search was about
inference on consoles, not specifically about console-authored games, so "first" here means "as far
as we know".

## Build and run

Needs: [Bun](https://bun.sh), Go, a C compiler, GNU make, and libdragon's MIPS toolchain. Commands
are run from the repository root.

### 1. Toolchain and tools

```sh
git clone --recursive https://github.com/epmatsw/n64-writes-pong && cd n64-writes-pong
export N64_INST=$PWD/toolchain        # install libdragon's GCC toolchain here first (see libdragon's docs)
scripts/build-sdk.sh                  # builds and installs libdragon (preview branch) into $N64_INST
(cd tools/agent-cli && go build -o ../../bin/agent-cli .)
```

### 2. Export the weights

Get a Q8_0 GGUF of `gemma-4-E2B-it` and the GGUF of its MTP drafter (llama.cpp's
`gemma4-assistant`). Weights are never committed here; use is subject to the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms).

```sh
export GEMMA_GGUF=/path/to/gemma-4-E2B-it-Q8_0.gguf
export GEMMA_MTP_GGUF=/path/to/mtp-gemma-4-E2B-it.gguf
mkdir -p build/gemma-data && ln -s "$PWD/build/gemma-data" src/llm/fsgemma && ln -s "$GEMMA_GGUF" src/llm/fsgemma/model.gguf
make -C src/llm gemma-host fsgemma/gemma-mtp.bin fsgemma/gemma-ckpt.bin fsgemma/gemma-out.txt
shasum -a 256 src/llm/fsgemma/gemma.bin src/llm/fsgemma/gemma-mtp.bin
# b837859e9cf731be319424808ce90238ee53e2cc94dc6fb3d69dd8b9548b2200  gemma.bin      (2,012,241,920 bytes)
# 44945cb2c17e557d2625830dc151adbcd31db62860c026d1642f79de149537ce  gemma-mtp.bin
```

This also builds `build/gemma` and `build/gemma-fence`, the PC builds of the engine.

### 3. Build the ROM

```sh
bun tools/gemma-hashes.ts samples/host-hashes-seed10.txt src/llm/fsgemma/hashes-seed10.bin --np 794 --ctx 2112 --seed 10 --batch 12
bin/agent-cli build llmgemma.z64 GEMMA_PROMPT=pong GEMMA_CTX=2112 GEMMA_WIN=384 GEMMA_BATCH=12 \
    GEMMA_NOUT=12 GEMMA_K=11 GEMMA_STEPS=1310 GEMMA_STAGES=3 GEMMA_HASHES=fsgemma/hashes-seed10.bin \
    GEMMA_CFLAGS="-DLLM_PI_FAST -DGM_STOP_FENCE -DGM_CKPT -DGM_CKPT_SECS=1800 -DGM_TEMP=0.7f -DGM_TOPP=0.9f -DGM_SEED=10"
shasum -a 256 src/llm/llmgemma.z64
# d95b58a2df17a98df038a3f2c4ce25d81b5d91613e5ddaac51cba42fa8ef77b8   the ROM that ran
```

Leave `GEMMA_HASHES` out for a ROM without the divergence alarm; change `-DGM_SEED` for another
program.

### 4. Run it on the console

On a freshly formatted FAT32 microSD card with the SummerCart64 menu (`sc64menu.n64`) in its root:

```
/n64-llm/gemma.bin         src/llm/fsgemma/gemma.bin
/n64-llm/gemma-mtp.bin     src/llm/fsgemma/gemma-mtp.bin
/n64-llm/gemma-ckpt.bin    src/llm/fsgemma/gemma-ckpt.bin   (16 MB of zeros: the checkpoint slots)
/n64-llm/gemma-out.txt     src/llm/fsgemma/gemma-out.txt    (64 KB of spaces: the output)
/llmgemma.z64              src/llm/llmgemma.z64
```

Open `llmgemma.z64` from the menu. The Expansion Pak is required. The screen shows `PROMPT n/794`,
then `TOK n` and `PASS n`, and at the end `DONE`, `SAVED TO`, `SD CARD`. If the power goes, open the
same ROM again: it resumes from the last checkpoint. To start over, copy fresh `gemma-ckpt.bin` and
`gemma-out.txt` to the card.

### 5. Get the program and build the game

```sh
bun tools/gemma-decode.ts src/llm/fsgemma/gemma.bin /path/to/card/n64-llm/gemma-out.txt --c > pong.c
bun tools/gemma-judge.ts pong pong.c       # one JSON line: compiles, runs, ball, bounces, paddle, ai, scores, returns
bun tools/game-build.ts pong.c             # build/game/pong/pong.z64
```

With the console's own output file from this repository, the first command reproduces
`samples/pong.c` and the last one `samples/pong.z64`, byte for byte:

```sh
bun tools/gemma-decode.ts src/llm/fsgemma/gemma.bin samples/gemma-out.txt --c | cmp - samples/pong.c
bun tools/game-build.ts samples/pong.c && cmp build/game/pong/pong.z64 samples/pong.z64
```

### The emulator and the gates

`scripts/build-emu.sh` builds `bin/gopher64-llm`: [gopher64](https://github.com/gopher64/gopher64)
v1.2.1 with [emu/gopher64-n64-llm.patch](emu/gopher64-n64-llm.patch), which adds an SD card image
of any size behind the emulated SummerCart64 (optionally written through, for checkpoint tests), a
timing model fitted to the real console and cartridge, and headless, unthrottled runs with a data
directory per instance. The SD images are made with macOS tools (`tools/sd-image.ts`).

```sh
bin/agent-cli gate gemman64t       # N64 ROM == PC build, the file cut to 2 layers (minutes)
bin/agent-cli gate gemmabitexact   # logits bit for bit, 2-layer and full file
bin/agent-cli gate gemmaspec       # draft-and-verify == one token per pass
bin/agent-cli gate gemmackpt       # checkpoints: on == off; power lost mid-checkpoint resumes with the same tokens
bin/agent-cli gate gemmaalarm      # the divergence alarm: match, flipped hashes, a flipped weight bit, resume
bin/agent-cli gate gemmafault      # SD faults: failed and late reads and writes, dead and stuck cards, damaged checkpoints
bin/agent-cli gate gemmatail       # a small cache run to its very end, drafts falling 11 -> 0
bin/agent-cli gate gemmadyn        # the Pong ROM's configuration on the full model, 40 tokens (about 30 minutes)
bin/agent-cli gate gemman64        # the full model, 4 greedy tokens (about 30 minutes)
```

The PC build runs the whole Pong prompt and program in a few minutes (3 min 20 s on 4 cores of
a desktop machine). With `GM_LOGHASH=1` its stderr has the `phash` and `lhash` lines of
`samples/host-hashes-seed10.txt`, and the text it prints is `samples/pong-host-prediction.c`:

```sh
IDS=$(bun -e 'console.log(JSON.parse(await Bun.file("tools/gemma-prompts.json").text()).prompts.find(p => p.name == "pong").ids.join(","))')
GM_KDYN=2112,48 GM_THREADS=4 GM_LOGHASH=1 build/gemma-fence src/llm/fsgemma/gemma.bin -i "$IDS" -n 1310 -t 5 -b 12 -c 2112 -w 384 \
    -m src/llm/fsgemma/gemma-mtp.bin -k 11 -T 0.7 -P 0.9 -S 10
```

`src/pitiming` builds `pitiming.z64` (the bus-timing sweep) and `pisoak.z64` (a long soak at a fast
setting) for checking another console and cartridge: `make -C src/pitiming`.

## Layout

| | |
| --- | --- |
| `src/llm/` | the engine: `gemma.c` (console and PC), `gemma_n64.inc` (SD and stream), `gemma_ckpt.inc` (checkpoints, output file), `rsp_matmul.S` (RSP microcode), `rspmm*.c` (its driver and the stage-buffer ring), `sc64sd.h`, `pifast.h`, `n64libm/` (newlib's float math for the PC build) |
| `src/game/game.h` | the prelude every generated game includes |
| `src/pitiming/` | cartridge-bus timing sweep and soak ROMs |
| `tools/` | exporters (`gemma-export.ts`, `gemma-mtp-export.ts`, `gguf.ts`), `gemma-decode.ts`, `gemma-judge.ts` with `game-host/`, `gemma-hashes.ts`, `game-build.ts`, `sd-image.ts`, `gemma-ref.ts` (tokenizes the prompt with llama.cpp), `agent-cli/` (build, run, gates) |
| `docs/engine.md` | the model, the memory map and the RSP kernels' integer arithmetic |
| `docs/index.html` | the project page (GitHub Pages), written by `tools/site-build.ts`; its link-preview card and icons by `tools/og-build.ts` |
| `samples/` | what the console wrote, the game ROM, photos and screenshots |
| `docs/play/` | the game in the browser: the ROM, the n64js bundle (MIT) and the page's player, built by `tools/play-build.ts` from `tools/play/` and checked by `tools/play-test.ts` |
| `emu/` | the gopher64 patch |

## Credits and license

- [libdragon](https://github.com/DragonMinded/libdragon), the open-source N64 SDK, and its rspq
  framework for custom RSP microcode.
- [gopher64](https://github.com/gopher64/gopher64), the emulator every test ran in. The patch in
  `emu/` is a change to gopher64 and falls under gopher64's GPL-3.0.
- [n64js](https://github.com/hulkholden/n64js) by Paul Holden, the JavaScript emulator that runs the
  game on the project page. `docs/play/n64js-core.js` is a build of it and
  `tools/play/n64js-v1.0.6.patch` is a change to it; both are under n64js's MIT licence
  (`docs/play/LICENSE-n64js.txt`).
- [newlib](https://sourceware.org/newlib/), the C library linked into `samples/pong.z64` (and its
  copy `docs/play/pong.z64`). Its notices are in `docs/play/LICENSE-pong-rom.txt`.
- [SummerCart64](https://summercart64.dev), the open-source flash cartridge.
- [Gemma](https://ai.google.dev/gemma) by Google; the weights are not part of this repository and
  are under the Gemma Terms of Use.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), whose Gemma-4 implementation, quantization
  formats and sampler the engine follows.
- `src/llm/n64libm/` is newlib's fdlibm float math, unchanged, with its original notices.

Everything in this repository is released into the public domain under the [Unlicense](UNLICENSE), except the three parts named above that carry their own terms: the gopher64 patch in `emu/` (GPL-3.0), `src/llm/n64libm/` (fdlibm's original notices) and the n64js build and patch (MIT). The generated program in `samples/` is the model's output, also dedicated to the public domain as far as anyone holds rights in it.

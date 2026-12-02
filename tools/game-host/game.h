// Host stand-in for src/game/game.h, used by tools/gemma-judge.ts to test a generated game without
// an N64: same API, no video. It plays HOST_FRAMES frames with a scripted controller and prints
// one JSON line describing what the game drew. Policy (env GAME_POLICY): none | cycle | random |
// up | down (hold that button) | pongbot (keeps the left paddle level with the ball) | snakebot (finds the snake's head and the food among the rects
// drawn and steers the head to the food). GAME_TRACE=file writes every frame's buttons and draw
// calls ("F frame buttons", "R x y w h c", "N x y v", "T x y text") for tools/gemma-judge.ts.
#ifndef GAME_H
#define GAME_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#define W 320
#define H 240
enum { UP, DOWN, LEFT, RIGHT, A, B, START };
enum { BLACK, WHITE, RED, GREEN, BLUE, YELLOW, CYAN, MAGENTA, ORANGE, GRAY };
#ifndef HOST_FRAMES
#define HOST_FRAMES 900
#endif
static uint32_t g_frame, g_rng = 0x2545F491u, g_h, g_prev_h, g_distinct, g_rects, g_texts, g_nums, g_offscreen, g_all = 1;
static int g_held[7], g_down[7], g_policy, g_num_min = 1 << 30, g_num_max = -(1 << 30), g_num_changes, g_last_nums[8], g_ni, g_over;
static uint32_t g_hist[64];
static FILE *g_trace;
typedef struct { int x, y, w, h, c; } g_rect;
#define G_MAXR 512
static g_rect g_cur[G_MAXR], g_p1[G_MAXR], g_p0[G_MAXR];
static int g_ncur, g_np1, g_np0, g_hx, g_hy, g_hdx, g_hdy, g_have_head;
static int g_in(const g_rect *a, int n, int x, int y) { for (int i = 0; i < n; i++) if (a[i].x == x && a[i].y == y) return 1; return 0; }
// snakebot: head = a small rect of the last frame that was not there the frame before; food = a
// small rect of another colour that was there in both. Steer along the larger distance, never back.
static int g_snakebot(void) {
    int head = -1, food = -1;
    for (int i = 0; i < g_np1; i++) if (g_p1[i].w <= 16 && g_p1[i].h <= 16 && !g_in(g_p0, g_np0, g_p1[i].x, g_p1[i].y)) { head = i; break; }
    if (head < 0) return -1;
    if (g_have_head) { g_hdx = g_p1[head].x - g_hx; g_hdy = g_p1[head].y - g_hy; }
    g_hx = g_p1[head].x; g_hy = g_p1[head].y; g_have_head = 1;
    for (int i = 0; i < g_np1; i++) if (i != head && g_p1[i].w <= 16 && g_p1[i].h <= 16 && g_p1[i].c != g_p1[head].c && g_in(g_p0, g_np0, g_p1[i].x, g_p1[i].y)) { food = i; break; }
    if (food < 0) return -1;
    int dx = g_p1[food].x - g_hx, dy = g_p1[food].y - g_hy, want;
    int horiz = dx != 0 && (abs(dx) >= abs(dy) || dy == 0);
    want = horiz ? (dx > 0 ? RIGHT : LEFT) : (dy > 0 ? DOWN : UP);
    // never ask for a reversal: turn towards the food on the other axis instead
    if ((want == RIGHT && g_hdx < 0) || (want == LEFT && g_hdx > 0)) want = dy >= 0 ? DOWN : UP;
    if ((want == DOWN && g_hdy < 0) || (want == UP && g_hdy > 0)) want = dx >= 0 ? RIGHT : LEFT;
    return want;
}
static void g_mix(int v) { g_h = (g_h ^ (uint32_t)v) * 0x01000193u; }
static void g_report(void) {
    printf("{\"frames\":%u,\"distinct\":%u,\"rects\":%u,\"texts\":%u,\"nums\":%u,\"offscreen\":%u,\"num_min\":%d,\"num_max\":%d,\"num_changes\":%d,\"over\":%d,\"all\":%u}\n",
           g_frame, g_distinct, g_rects, g_texts, g_nums, g_offscreen, g_nums ? g_num_min : 0, g_nums ? g_num_max : 0, g_num_changes, g_over, g_all);
    fflush(stdout);
}
__attribute__((constructor)) static void g_watchdog(void) { alarm(10); } // also for programs that never call init()
static void init(void) {
    const char *p = getenv("GAME_POLICY");
    g_policy = !p ? 0 : !strcmp(p, "cycle") ? 1 : !strcmp(p, "random") ? 2 : !strcmp(p, "up") ? 3 : !strcmp(p, "down") ? 4 : !strcmp(p, "snakebot") ? 5 : !strcmp(p, "pongbot") ? 6 : 0;
    const char *tr = getenv("GAME_TRACE"); if (tr) g_trace = fopen(tr, "w");
    const char *s = getenv("GAME_SEED"); if (s) g_rng ^= (uint32_t)atoi(s) * 2654435761u;
    alarm(10);
}
// pongbot: the paddle is the tall rect in the left half, the ball a small rect that moved since
// the frame before (same draw-call index). Keep the paddle's middle level with the ball's.
static int g_pongbot(void) {
    int pad = -1, ball = -1;
    for (int i = 0; i < g_np1; i++) {
        if (pad < 0 && g_p1[i].h >= 2 * g_p1[i].w && g_p1[i].h >= 20 && g_p1[i].h < 200 && g_p1[i].x < 160) pad = i;
        if (ball < 0 && g_p1[i].w <= 16 && g_p1[i].h <= 16 && i < g_np0 && (g_p1[i].x != g_p0[i].x || g_p1[i].y != g_p0[i].y)) ball = i;
    }
    if (pad < 0 || ball < 0) return -1;
    int pc = g_p1[pad].y + g_p1[pad].h / 2, bc = g_p1[ball].y + g_p1[ball].h / 2;
    return bc < pc - 4 ? UP : bc > pc + 4 ? DOWN : -1;
}
static uint32_t g_r2 = 12345;
static void frame(int fps) {
    (void)fps;
    if (g_frame) { // close the previous frame
        int seen = 0; for (int i = 0; i < 64; i++) if (g_hist[i] == g_h) seen = 1;
        g_all = (g_all ^ g_h) * 0x01000193u;
        if (!seen) { g_hist[g_distinct % 64] = g_h; g_distinct++; }
    }
    if (g_frame >= HOST_FRAMES) { g_report(); if (g_trace) fclose(g_trace); exit(0); }
    memcpy(g_p0, g_p1, sizeof g_p0); g_np0 = g_np1; memcpy(g_p1, g_cur, sizeof g_p1); g_np1 = g_ncur; g_ncur = 0;
    int prev[7]; memcpy(prev, g_held, sizeof prev); memset(g_held, 0, sizeof g_held);
    if (g_policy == 1) { static const char seq[] = "RRRRDDDDLLLLUUUU..A.S"; char c = seq[(g_frame / 6) % (sizeof seq - 1)]; const char *k = "UDLRABS"; for (int i = 0; i < 7; i++) if (c == k[i]) g_held[i] = 1; }
    if (g_policy == 2) { static int cur; if (g_frame % 5 == 0) { g_r2 = g_r2 * 1664525u + 1013904223u; cur = (g_r2 >> 16) % 8; } if (cur < 7) g_held[cur] = 1; }
    if (g_policy == 3) g_held[UP] = 1;
    if (g_policy == 4) g_held[DOWN] = 1;
    if (g_policy == 5) { int b = g_snakebot(); if (b >= 0) g_held[b] = 1; if (g_frame % 120 == 119) g_held[START] = 1; }
    if (g_policy == 6) { int b = g_pongbot(); if (b >= 0) g_held[b] = 1; }
    for (int i = 0; i < 7; i++) g_down[i] = g_held[i] && !prev[i];
    if (g_trace) { int bits = 0; for (int i = 0; i < 7; i++) bits |= g_held[i] << i; fprintf(g_trace, "F %u %d\n", g_frame, bits); }
    g_h = 0x811c9dc5u; g_ni = 0; g_frame++;
}
static int btn(int b) { return b >= 0 && b < 7 ? g_held[b] : 0; }
static int pressed(int b) { return b >= 0 && b < 7 ? g_down[b] : 0; }
static int btn2(int b) { return 0; }
static int pressed2(int b) { return 0; }
static void clear(int c) { g_mix(c); }
static void rect(int x, int y, int w, int h, int c) {
    g_mix(x); g_mix(y); g_mix(w); g_mix(h); g_mix(c); g_rects++;
    if (g_ncur < G_MAXR) g_cur[g_ncur++] = (g_rect){ x, y, w, h, c };
    if (g_trace) fprintf(g_trace, "R %d %d %d %d %d\n", x, y, w, h, c);
    if (x + w <= 0 || y + h <= 0 || x >= W || y >= H || w <= 0 || h <= 0) g_offscreen++;
}
static void text(int x, int y, const char *s, int c) { if (g_trace) fprintf(g_trace, "T %d %d %s\n", x, y, s); g_mix(x); g_mix(y); g_mix(c); if (strstr(s, "OVER") || strstr(s, "over") || strstr(s, "Over")) g_over = 1; for (; *s; s++) g_mix(*s); g_texts++; }
static void num(int x, int y, int v, int c) {
    g_mix(x); g_mix(y); g_mix(v); g_nums++;
    if (g_trace) fprintf(g_trace, "N %d %d %d\n", x, y, v);
    if (v < g_num_min) g_num_min = v;
    if (v > g_num_max) g_num_max = v;
    if (g_ni < 8) { if (g_frame > 1 && g_last_nums[g_ni] != v) g_num_changes++; g_last_nums[g_ni++] = v; }
}
static int rnd(int n) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return n > 0 ? (int)(g_rng % (uint32_t)n) : 0; }
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

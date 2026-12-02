// game.h: the fixed prelude every generated game includes. It is plumbing only: video and
// controller setup, frame pacing, and four drawing calls. It holds no game state and no game
// rules (no grid, no sprites, no collision, no score, no movement). Everything a game does is
// in the C file the model writes.
//
//   init()                     video (320x240), controller, random seed
//   frame(fps)                 show the last frame, wait for the next tick, read the controller
//   btn(B) / pressed(B)        button held / went down this frame (player 1); btn2/pressed2: player 2
//   clear(c)  rect(x,y,w,h,c)  num(x,y,v,c)  text(x,y,"..",c)     drawing, pixel coordinates
//   rnd(n)                     random integer in 0..n-1
// Buttons: UP DOWN LEFT RIGHT A B START.  Colours: BLACK WHITE RED GREEN BLUE YELLOW CYAN
// MAGENTA ORANGE GRAY.  W and H are the screen size.
//
// Build flags (test hooks, not used by the games): -DAUTOPLAY='"RRDDLLUU"' replaces the
// controller with that script, one letter per AUTOPLAY_HOLD frames (U D L R A B S, '.' = none).
#ifndef GAME_H
#define GAME_H
#include <libdragon.h>

#define W 320
#define H 240
enum { UP, DOWN, LEFT, RIGHT, A, B, START };
enum { BLACK, WHITE, RED, GREEN, BLUE, YELLOW, CYAN, MAGENTA, ORANGE, GRAY };

static surface_t *g_disp;
static uint32_t g_frame, g_rng = 0x2545F491u;
static uint64_t g_next;
static joypad_buttons_t g_held[2], g_down[2];
#ifndef AUTOPLAY_HOLD
#define AUTOPLAY_HOLD 4
#endif

static void init(void) {
    debug_init_isviewer();
    debug_init_usblog();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE);
    joypad_init();
    g_rng ^= (uint32_t)get_ticks();
    debugf("[game] init\n");
}

static int g_bit(joypad_buttons_t b, int which) {
    switch (which) {
    case UP: return b.d_up; case DOWN: return b.d_down; case LEFT: return b.d_left; case RIGHT: return b.d_right;
    case A: return b.a; case B: return b.b; case START: return b.start;
    }
    return 0;
}

static void frame(int fps) {
    if (g_disp) display_show(g_disp);
    if (fps < 1) fps = 1;
    if (fps > 60) fps = 60;
    uint64_t now = get_ticks();
    if (g_next < now) g_next = now;
    while (get_ticks() < g_next) { }
    g_next += TICKS_PER_SECOND / fps;
    g_disp = display_get();
    joypad_poll();
    for (int p = 0; p < 2; p++) {
        g_held[p] = joypad_get_buttons(p == 0 ? JOYPAD_PORT_1 : JOYPAD_PORT_2);
        g_down[p] = joypad_get_buttons_pressed(p == 0 ? JOYPAD_PORT_1 : JOYPAD_PORT_2);
    }
#ifdef AUTOPLAY
    {
        static const char script[] = AUTOPLAY;
        static const char keys[] = "UDLRABS";
        char c = script[(g_frame / AUTOPLAY_HOLD) % (sizeof script - 1)];
        memset(g_held, 0, sizeof g_held); memset(g_down, 0, sizeof g_down);
        joypad_buttons_t b = {0};
        if (c == 'U') b.d_up = 1; if (c == 'D') b.d_down = 1; if (c == 'L') b.d_left = 1; if (c == 'R') b.d_right = 1;
        if (c == 'A') b.a = 1; if (c == 'B') b.b = 1; if (c == 'S') b.start = 1;
        g_held[0] = g_held[1] = b;
        if (g_frame % AUTOPLAY_HOLD == 0) g_down[0] = g_down[1] = b;
        (void)keys;
    }
#endif
    if (g_frame % 60 == 0) debugf("[game] frame %lu\n", (unsigned long)g_frame);
    g_frame++;
}

static int btn(int b) { return g_bit(g_held[0], b); }
static int pressed(int b) { return g_bit(g_down[0], b); }
static int btn2(int b) { return g_bit(g_held[1], b); }
static int pressed2(int b) { return g_bit(g_down[1], b); }

static uint32_t g_color(int c) {
    static const uint8_t pal[10][3] = {{0,0,0},{255,255,255},{230,40,40},{40,200,60},{50,90,255},{250,220,40},
                                       {40,220,220},{220,60,220},{255,140,30},{120,120,120}};
    if (c < 0 || c > 9) c = 1;
    return graphics_make_color(pal[c][0], pal[c][1], pal[c][2], 255);
}
static void clear(int c) { if (g_disp) graphics_fill_screen(g_disp, g_color(c)); }
static void rect(int x, int y, int w, int h, int c) {
    if (!g_disp) return;
    if (x < 0) { w += x; x = 0; }
    if (y < 0) { h += y; y = 0; }
    if (x + w > W) w = W - x;
    if (y + h > H) h = H - y;
    if (w > 0 && h > 0) graphics_draw_box(g_disp, x, y, w, h, g_color(c));
}
static void text(int x, int y, const char *s, int c) {
    if (!g_disp || x < 0 || y < 0 || y > H - 8) return;
    graphics_set_color(g_color(c), 0);
    graphics_draw_text(g_disp, x, y, s);
}
static void num(int x, int y, int v, int c) {
    char buf[16];
    snprintf(buf, sizeof buf, "%d", v);
    text(x, y, buf, c);
}
// A generated program may seed the C library with srand(time(NULL)) (Gemma does, in 18 of 20
// programs). libdragon turns exactly that text into an assertion, because the console may have no
// clock: the game stops before its first frame. So the srand macro is removed here and the build
// wraps time() (--wrap time in tools/game-build.ts) to answer with the tick counter.
#undef srand
long long __wrap_time(void *t) { (void)t; return (long long)(get_ticks() >> 10); }

static int rnd(int n) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return n > 0 ? (int)(g_rng % (uint32_t)n) : 0;
}
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

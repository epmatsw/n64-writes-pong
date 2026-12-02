// Linked into every judged program (tools/gemma-judge.ts): time() answers GAME_TIME (default 1),
// so a program that calls srand(time(NULL)) serves the same way on every run. On the N64,
// src/game/game.h wraps time() to the tick counter, so the value differs run to run there too;
// the judge runs each program under several fixed values instead.
#include <stdlib.h>
#include <time.h>
time_t time(time_t *t) { const char *s = getenv("GAME_TIME"); time_t v = s ? (time_t)atoll(s) : 1; if (t) *t = v; return v; }

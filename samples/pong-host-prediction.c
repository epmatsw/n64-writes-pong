#include "game.h"
#include <stdlib.h>
#include <time.h>

// Game state variables
int p1_y, p2_y;
int ball_x, ball_y;
int ball_vx, ball_vy;
int p1_score, p2_score;

// Paddle dimensions
#define PADDLE_WIDTH 8
#define PADDLE_HEIGHT 40

void serve(void) {
    ball_x = 160;
    ball_y = 120;
    ball_vx = (rnd(2) == 0) ? 3 : -3;
    ball_vy = rnd(5) - 2; // -2, -1, 0, 1, 2
}

void update(void) {
    // Player 1 movement
    if (btn(UP) && p1_y > 0) {
        p1_y -= 4;
    }
    if (btn(DOWN) && p1_y < 240 - PADDLE_HEIGHT) {
        p1_y += 4;
    }

    // Computer (P2) movement
    if (ball_x < 304 - PADDLE_WIDTH / 2) {
        p2_y -= 2;
    } else if (ball_x > 304 + PADDLE_WIDTH / 2) {
        p2_y += 2;
    }

    // Ball movement
    ball_x += ball_vx;
    ball_y += ball_vy;

    // Wall collision (Top/Bottom)
    if (ball_y <= 0 || ball_y >= 240 - 8) {
        ball_vy *= -1;
    }

    // Paddle collision (P1)
    if (ball_x <= 8 + PADDLE_WIDTH && ball_x >= 8 && ball_y + 8 > p1_y && ball_y < p1_y + PADDLE_HEIGHT) {
        ball_vx *= -1;
    }

    // Paddle collision (P2)
    if (ball_x >= 304 - PADDLE_WIDTH / 2 - 8 && ball_x <= 304 && ball_y + 8 > p2_y && ball_y < p2_y + PADDLE_HEIGHT) {
        ball_vx *= -1;
    }

    // Scoring (Left/Right walls)
    if (ball_x < 0) {
        p2_score++;
        serve();
    } else if (ball_x > 320) {
        p1_score++;
        serve();
    }
}

void draw(void) {
    clear(BLACK);

    // Draw Paddles (White)
    rect(8, p1_y, PADDLE_WIDTH, PADDLE_HEIGHT, WHITE);
    rect(304 - PADDLE_WIDTH / 2, p2_y, PADDLE_WIDTH, PADDLE_HEIGHT, WHITE);

    // Draw Ball (White)
    rect(ball_x, ball_y, 8, 8, WHITE);

    // Draw Scores
    text(10, 10, "P1: ", WHITE);
    num(100, 10, p1_score, WHITE);

    text(10, 30, "P2: ", WHITE);
    num(100, 30, p2_score, WHITE);
}

int main(void) {
    init();
    p1_y = 120;
    p2_y = 120;
    p1_score = 0;
    p2_score = 0;

    serve();

    while (1) {
        frame(60);
        update();
        draw();
    }
}

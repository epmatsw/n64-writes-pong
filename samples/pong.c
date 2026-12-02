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

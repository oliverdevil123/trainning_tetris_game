# tetris_game.py (FIXED FULL VERSION)

import pygame
import sys
import random
import numpy as np
import copy
import time

# Game constants
BOARD_WIDTH = 10
BOARD_HEIGHT = 20
BLOCK = 30
FPS = 60

# Tetromino shapes (rotations given as list of matrices)
TETROMINOS = {
    'I': [
        [[1,1,1,1]],
        [[1],[1],[1],[1]]
    ],
    'O': [
        [[1,1],
         [1,1]]
    ],
    'T': [
        [[0,1,0],
         [1,1,1]],
        [[1,0],
         [1,1],
         [1,0]],
        [[1,1,1],
         [0,1,0]],
        [[0,1],
         [1,1],
         [0,1]]
    ],
    'S': [
        [[0,1,1],
         [1,1,0]],
        [[1,0],
         [1,1],
         [0,1]]
    ],
    'Z': [
        [[1,1,0],
         [0,1,1]],
        [[0,1],
         [1,1],
         [1,0]]
    ],
    'J': [
        [[1,0,0],
         [1,1,1]],
        [[1,1],
         [1,0],
         [1,0]],
        [[1,1,1],
         [0,0,1]],
        [[0,1],
         [0,1],
         [1,1]]
    ],
    'L': [
        [[0,0,1],
         [1,1,1]],
        [[1,0],
         [1,0],
         [1,1]],
        [[1,1,1],
         [1,0,0]],
        [[1,1],
         [0,1],
         [0,1]]
    ]
}

COLORS = {
    'I': (0,240,240),
    'O': (240,240,0),
    'T': (160,0,240),
    'S': (0,240,0),
    'Z': (240,0,0),
    'J': (0,0,240),
    'L': (240,160,0)
}

def rotate_shape(shape):
    return [list(row) for row in zip(*shape[::-1])]

def matrix_width(mat):
    return len(mat[0])

def matrix_height(mat):
    return len(mat)

class Piece:
    def __init__(self, shape_key):
        self.key = shape_key
        self.rotations = TETROMINOS[shape_key]
        self.rotation = 0
        self.shape = self.rotations[self.rotation]
        self.x = BOARD_WIDTH // 2 - matrix_width(self.shape)//2
        self.y = 0

    def rotate(self):
        self.rotation = (self.rotation + 1) % len(self.rotations)
        self.shape = self.rotations[self.rotation]

    def set_rotation(self, r):
        self.rotation = r % len(self.rotations)
        self.shape = self.rotations[self.rotation]


class TetrisEnv:
    def __init__(self, seed=None):
        self.board = np.zeros((BOARD_HEIGHT, BOARD_WIDTH), dtype=int)
        self.score = 0
        self.lines = 0
        self.game_over = False
        self.rng = random.Random(seed)
        self.current = self._next_piece()
        self.next_piece_key = self._random_piece_key()
        self.last_cleared = 0

    def _random_piece_key(self):
        return self.rng.choice(list(TETROMINOS.keys()))

    def _next_piece(self):
        k = self._random_piece_key()
        return Piece(k)

    def spawn(self):
        self.current = Piece(self.next_piece_key)
        self.next_piece_key = self._random_piece_key()
        if not self.valid_position(self.current, self.current.x, self.current.y):
            self.game_over = True

    def valid_position(self, piece, x, y):
        for r in range(len(piece.shape)):
            for c in range(len(piece.shape[0])):
                if piece.shape[r][c]:
                    bx = x + c
                    by = y + r
                    if bx < 0 or bx >= BOARD_WIDTH or by < 0 or by >= BOARD_HEIGHT:
                        return False
                    if self.board[by, bx]:
                        return False
        return True

    def lock_piece(self, piece):
        for r in range(len(piece.shape)):
            for c in range(len(piece.shape[0])):
                if piece.shape[r][c]:
                    self.board[piece.y + r, piece.x + c] = 1
        cleared = self.clear_lines()
        self.lines += cleared
        self.score += cleared * 100
        self.last_cleared = cleared
        self.spawn()

    def clear_lines(self):
        new_board = []
        cleared = 0
        for row in self.board:
            if all(row):
                cleared += 1
            else:
                new_board.append(row)
        while len(new_board) < BOARD_HEIGHT:
            new_board.insert(0, np.zeros(BOARD_WIDTH, dtype=int))
        self.board = np.array(new_board)
        return cleared

    def step(self, action):
        if self.game_over:
            return 0, True

        piece = Piece(self.current.key)
        piece.set_rotation(action[0])
        piece.x = action[1]
        piece.y = 0

        while self.valid_position(piece, piece.x, piece.y + 1):
            piece.y += 1

        if not self.valid_position(piece, piece.x, piece.y):
            self.game_over = True
            return 0, True

        self.lock_piece(piece)
        return self.last_cleared, self.game_over

    def get_legal_actions(self):
        acts = []
        for r_idx in range(len(TETROMINOS[self.current.key])):
            w = len(TETROMINOS[self.current.key][r_idx][0])
            for col in range(BOARD_WIDTH - w + 1):
                p = Piece(self.current.key)
                p.set_rotation(r_idx)
                p.x = col
                p.y = 0
                if self.valid_position(p, p.x, p.y):
                    acts.append((r_idx, col))
        return acts

    def features(self, board=None):
        b = board if board is not None else self.board
        heights = np.zeros(BOARD_WIDTH, dtype=int)
        for c in range(BOARD_WIDTH):
            col = b[:, c]
            if col.any():
                heights[c] = BOARD_HEIGHT - np.argmax(col)
            else:
                heights[c] = 0
        aggregate = int(np.sum(heights))

        holes = 0
        for c in range(BOARD_WIDTH):
            col = b[:, c]
            seen = False
            for r in range(BOARD_HEIGHT):
                if col[r]:
                    seen = True
                elif seen:
                    holes += 1

        bumpiness = int(np.sum(np.abs(np.diff(heights))))
        return {'aggregate_height': aggregate, 'holes': holes, 'bumpiness': bumpiness}

    def clone_and_place(self, r, col):
        env = copy.deepcopy(self)
        p = Piece(self.current.key)
        p.set_rotation(r)
        p.x = col
        p.y = 0

        if not env.valid_position(p, p.x, p.y):
            return None, -9999

        while env.valid_position(p, p.x, p.y + 1):
            p.y += 1

        for rr in range(len(p.shape)):
            for cc in range(len(p.shape[0])):
                if p.shape[rr][cc]:
                    env.board[p.y + rr, p.x + cc] = 1

        cleared = env.clear_lines()
        return env.board, cleared


# -------- DRAW FUNCTIONS --------
def draw_board(screen, board, ox=20, oy=60):
    for r in range(BOARD_HEIGHT):
        for c in range(BOARD_WIDTH):
            rect = pygame.Rect(ox + c*BLOCK, oy + r*BLOCK, BLOCK, BLOCK)
            if board[r,c]:
                pygame.draw.rect(screen, (200,200,200), rect)
                pygame.draw.rect(screen, (0,0,0), rect, 1)
            else:
                pygame.draw.rect(screen, (30,30,30), rect)
                pygame.draw.rect(screen, (60,60,60), rect, 1)

def draw_piece(screen, piece, ox=20, oy=60):
    color = COLORS[piece.key]
    for r in range(len(piece.shape)):
        for c in range(len(piece.shape[0])):
            if piece.shape[r][c]:
                rect = pygame.Rect(ox + (piece.x + c)*BLOCK, oy + (piece.y + r)*BLOCK, BLOCK, BLOCK)
                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, (0,0,0), rect, 1)


# -------- MAIN GAME ----------
def run_game(agent=None, load_agent_weights=None):
    pygame.init()
    screen = pygame.display.set_mode((BOARD_WIDTH*BLOCK + 200, BOARD_HEIGHT*BLOCK + 100))
    clock = pygame.time.Clock()
    pygame.display.set_caption("Tetris - Play (arrows) / Agent")

    env = TetrisEnv()
    env.spawn()
    fall_speed = 0.5
    last_move_down = time.time()
    paused = False

    # ----- FIX: kiểm tra agent đúng cách -----
    if agent is not None:
        weights = np.array(load_agent_weights if load_agent_weights is not None else agent, dtype=float).flatten()
    else:
        weights = None

    while True:
        screen.fill((10,10,10))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            # ----- CHẾ ĐỘ NGƯỜI CHƠI -----
            if agent is None:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT:
                        if env.valid_position(env.current, env.current.x - 1, env.current.y):
                            env.current.x -= 1

                    elif event.key == pygame.K_RIGHT:
                        if env.valid_position(env.current, env.current.x + 1, env.current.y):
                            env.current.x += 1

                    elif event.key == pygame.K_UP:
                        env.current.rotate()
                        if not env.valid_position(env.current, env.current.x, env.current.y):
                            # undo rotation (3 lần)
                            env.current.rotate()
                            env.current.rotate()
                            env.current.rotate()

                    elif event.key == pygame.K_DOWN:
                        # soft drop 1
                        if env.valid_position(env.current, env.current.x, env.current.y + 1):
                            env.current.y += 1

                    elif event.key == pygame.K_SPACE:
                        # ----- FIX: SPACE = drop nhanh (không hard drop) -----
                        for _ in range(3):  # chỉnh tốc độ rơi mỗi lần SPACE
                            if env.valid_position(env.current, env.current.x, env.current.y + 1):
                                env.current.y += 1
                            else:
                                break

                if event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                    paused = not paused

        # ======= AGENT MODE =======
        if agent is not None and not env.game_over:
            legal = env.get_legal_actions()
            best_score = -1e9
            best_act = None

            for act in legal:
                board_after, cleared = env.clone_and_place(act[0], act[1])
                if board_after is None:
                    continue

                feats = env.features(board_after)
                vec = np.array([
                    feats['aggregate_height'],
                    feats['holes'],
                    feats['bumpiness'],
                    cleared
                ], dtype=float)

                sc = np.dot(weights, vec)
                if sc > best_score:
                    best_score = sc
                    best_act = act

            if best_act:
                env.step(best_act)
            time.sleep(0.06)

        else:
            # Natural gravity
            if not paused and time.time() - last_move_down > fall_speed:
                if env.valid_position(env.current, env.current.x, env.current.y + 1):
                    env.current.y += 1
                else:
                    env.lock_piece(env.current)
                last_move_down = time.time()

        # DRAW UI ------------------------
        draw_board(screen, env.board)
        draw_piece(screen, env.current)

        font = pygame.font.SysFont('Arial', 18)
        screen.blit(font.render(f"Score: {env.score}", True, (200,200,200)), (BOARD_WIDTH*BLOCK + 30, 80))
        screen.blit(font.render(f"Lines: {env.lines}", True, (200,200,200)), (BOARD_WIDTH*BLOCK + 30, 110))
        screen.blit(font.render("Arrows: move/rotate | Space: fast drop", True, (200,200,200)), (20, 10))

        if env.game_over:
            go = pygame.font.SysFont('Arial', 36).render("GAME OVER", True, (255,50,50))
            screen.blit(go, (BOARD_WIDTH*BLOCK//2 - 80, BOARD_HEIGHT*BLOCK//2 - 20))

        pygame.display.flip()
        clock.tick(FPS)



# -------- ENTRY POINT ----------
if __name__ == "__main__":
    import os, traceback
    print("CWD:", os.getcwd())
    print("Files:", os.listdir("."))

    if len(sys.argv) > 1 and sys.argv[1] == "ai":
        try:
            w = np.load("best_weights.npy", allow_pickle=True)
            w = np.array(w, float).flatten()
            print("Loaded weights:", w)

            if w.size != 4:
                print("WARNING: expected 4 weights but got", w.size)

            run_game(agent=w)

        except Exception as e:
            print("Failed to load agent weights:")
            traceback.print_exc()
            sys.exit(1)
    else:
        run_game()

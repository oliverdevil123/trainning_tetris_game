# ai_train.py
# Train a simple heuristic-based agent by evolving weights.
# No deep learning libs required. Uses the TetrisEnv from tetris_game.py

import numpy as np
import random
from tetris_game import TetrisEnv
import os

POP_SIZE = 50
GENERATIONS = 6
MUTATION_RATE = 0.2
MUTATION_SCALE = 0.5
EPISODES_PER_EVAL = 3
TIMEOUT_MOVES = 1000  # cap moves per episode

def evaluate_weights(weights, rng_seed=None):
    rng = random.Random(rng_seed)
    total_lines = 0
    for ep in range(EPISODES_PER_EVAL):
        env = TetrisEnv(seed=rng.randint(0,1<<30))
        env.spawn()
        moves = 0
        while not env.game_over and moves < TIMEOUT_MOVES:
            legal = env.get_legal_actions()
            if not legal:
                break
            best_score = -1e9
            best_act = None
            for act in legal:
                board_after, cleared = env.clone_and_place(act[0], act[1])
                if board_after is None:
                    continue
                feats = env.features(board_after)
                vec = np.array([feats['aggregate_height'], feats['holes'], feats['bumpiness'], cleared], dtype=float)
                sc = np.dot(weights, vec)
                if sc > best_score:
                    best_score = sc
                    best_act = act
            if best_act is None:
                break
            env.step(best_act)
            moves += 1
        total_lines += env.lines
    return total_lines / EPISODES_PER_EVAL

def random_weights():
    # 4 features: aggregate_height, holes, bumpiness, cleared_lines
    return np.random.uniform(-1, 1, size=4)

def mutate(w):
    new = w.copy()
    for i in range(len(new)):
        if random.random() < MUTATION_RATE:
            new[i] += np.random.normal(0, MUTATION_SCALE)
    return new

def evolve():
    # initialize population
    pop = [random_weights() for _ in range(POP_SIZE)]
    best = None
    best_score = -1
    for gen in range(GENERATIONS):
        scores = []
        for i,ind in enumerate(pop):
            sc = evaluate_weights(ind)
            scores.append((sc, ind))
        scores.sort(key=lambda x: x[0], reverse=True)
        topk = scores[:POP_SIZE//4]
        if scores[0][0] > best_score:
            best_score = scores[0][0]
            best = scores[0][1].copy()
        print(f"Gen {gen+1:03d} best avg lines: {scores[0][0]:.2f}, overall best: {best_score:.2f}")
        # create new population
        newpop = [topk[0][1].copy()]  # keep best
        while len(newpop) < POP_SIZE:
            parent = random.choice(topk)[1]
            child = mutate(parent)
            newpop.append(child)
        pop = newpop
    return best, best_score

if __name__ == "__main__":
    best_w, best_sc = evolve()
    print("Finished. Best score (avg lines):", best_sc)
    np.save("best_weights.npy", best_w)
    print("Saved best_weights.npy. You can run `python tetris_game.py ai` to watch it play.")

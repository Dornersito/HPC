import argparse
import csv
import os
import random
import time

import numpy as np
from numba import cuda


EMPTY = "."
HUMAN = "H"
ZOMBIE = "Z"
WALL = "#"
ESCAPED = "E"

INF_DIST = np.int32(1 << 30)

COLORS = {
    HUMAN: "\033[96mH\033[0m",
    ZOMBIE: "\033[91mZ\033[0m",
    ESCAPED: "\033[93mE\033[0m",
    WALL: "\033[90m#\033[0m",
    EMPTY: "\033[37m.\033[0m",
}

@cuda.jit
def nearest_human_kernel(zombies, humans, targets):
    i = cuda.grid(1)
    num_zombies = zombies.shape[0]
    num_humans = humans.shape[0]

    if i >= num_zombies:
        return

    zx = zombies[i, 0]
    zy = zombies[i, 1]

    best_x = humans[0, 0]
    best_y = humans[0, 1]
    best_dist = abs(zx - best_x) + abs(zy - best_y)

    for j in range(1, num_humans):
        hx = humans[j, 0]
        hy = humans[j, 1]
        dist = abs(zx - hx) + abs(zy - hy)
        if dist < best_dist:
            best_dist = dist
            best_x = hx
            best_y = hy

    targets[i, 0] = best_x
    targets[i, 1] = best_y



@cuda.jit
def cell_distances_kernel(humans, zombies, out):
    i = cuda.grid(1)
    num_humans = humans.shape[0]
    num_zombies = zombies.shape[0]

    if i >= num_humans:
        return

    hx = humans[i, 0]
    hy = humans[i, 1]

    b0 = 1 << 30
    b1 = 1 << 30
    b2 = 1 << 30
    b3 = 1 << 30
    b4 = 1 << 30

    for j in range(num_zombies):
        zx = zombies[j, 0]
        zy = zombies[j, 1]

        d = abs(hx - zx) + abs(hy - zy)
        if d < b0:
            b0 = d

        d = abs(hx - zx) + abs(hy - 1 - zy)
        if d < b1:
            b1 = d

        d = abs(hx - zx) + abs(hy + 1 - zy)
        if d < b2:
            b2 = d

        d = abs(hx - 1 - zx) + abs(hy - zy)
        if d < b3:
            b3 = d

        d = abs(hx + 1 - zx) + abs(hy - zy)
        if d < b4:
            b4 = d

    out[i, 0] = b0
    out[i, 1] = b1
    out[i, 2] = b2
    out[i, 3] = b3
    out[i, 4] = b4


def nearest_humans_for_zombies_gpu(zombies_np, humans_np, threads_per_block=128):
    num_zombies = zombies_np.shape[0]
    targets = np.empty((num_zombies, 2), dtype=np.int32)

    if humans_np.shape[0] == 0:
        targets[:, 0] = -1
        targets[:, 1] = -1
        return targets

    d_zombies = cuda.to_device(zombies_np)
    d_humans = cuda.to_device(humans_np)
    d_targets = cuda.device_array((num_zombies, 2), dtype=np.int32)

    blocks = (num_zombies + threads_per_block - 1) // threads_per_block
    nearest_human_kernel[blocks, threads_per_block](d_zombies, d_humans, d_targets)
    d_targets.copy_to_host(targets)
    return targets


def cell_distances_gpu(humans_np, zombies_np, threads_per_block=128):
    num_humans = humans_np.shape[0]
    out = np.empty((num_humans, 5), dtype=np.int32)

    if num_humans == 0:
        return out

    if zombies_np.shape[0] == 0:
        out[:] = INF_DIST
        return out

    d_humans = cuda.to_device(humans_np)
    d_zombies = cuda.to_device(zombies_np)
    d_out = cuda.device_array((num_humans, 5), dtype=np.int32)

    blocks = (num_humans + threads_per_block - 1) // threads_per_block
    cell_distances_kernel[blocks, threads_per_block](d_humans, d_zombies, d_out)
    d_out.copy_to_host(out)
    return out


def create_grid(width, height):
    return [[EMPTY for _ in range(width)] for _ in range(height)]


def random_empty_cell(grid, width, height, interior=False):
    x0, x1 = (1, width - 2) if interior else (0, width - 1)
    y0, y1 = (1, height - 2) if interior else (0, height - 1)
    while True:
        x = random.randint(x0, x1)
        y = random.randint(y0, y1)
        if grid[y][x] == EMPTY:
            return x, y


def place_random(grid, width, height, symbol, amount, interior=False):
    positions = []
    for _ in range(amount):
        x, y = random_empty_cell(grid, width, height, interior)
        grid[y][x] = symbol
        positions.append((x, y))
    return positions


def neighbors(grid, width, height, x, y):
    result = []
    for nx, ny in [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]:
        if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] != WALL:
            result.append((nx, ny))
    return result


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def offset_to_col(dx, dy):
    # Mapea el desplazamiento de un vecino a la columna de cell_distances.
    if dx == 0 and dy == -1:
        return 1
    if dx == 0 and dy == 1:
        return 2
    if dx == -1 and dy == 0:
        return 3
    return 4  # (dx == 1 and dy == 0)


def is_border(x, y, width, height):
    return x == 0 or x == width - 1 or y == 0 or y == height - 1


def move_humans(grid, width, height, humans, cell_dists, prev_pos):
    new_humans = []
    newly_escaped = []
    new_prev = {}

    for i, human in enumerate(humans):
        hx, hy = human
        prev = prev_pos.get(human)
        possible_moves = neighbors(grid, width, height, hx, hy)
        random.shuffle(possible_moves)

        best_move = human
        best_dist = cell_dists[i, 0]

        for move in possible_moves:
            mx, my = move
            if grid[my][mx] not in (EMPTY, ESCAPED) or move == prev:
                continue
            dist = cell_dists[i, offset_to_col(mx - hx, my - hy)]
            if dist > best_dist:
                best_dist = dist
                best_move = move

        if best_move == human:
            for move in possible_moves:
                mx, my = move
                if grid[my][mx] not in (EMPTY, ESCAPED):
                    continue
                dist = cell_dists[i, offset_to_col(mx - hx, my - hy)]
                if dist > best_dist:
                    best_dist = dist
                    best_move = move

        old_x, old_y = human
        new_x, new_y = best_move

        if best_move != human:
            grid[old_y][old_x] = EMPTY

        if is_border(new_x, new_y, width, height):
            grid[new_y][new_x] = ESCAPED
            newly_escaped.append(best_move)
        else:
            grid[new_y][new_x] = HUMAN
            new_humans.append((new_x, new_y))
            new_prev[(new_x, new_y)] = human

    return new_humans, newly_escaped, new_prev


def move_zombies_gpu(grid, width, height, humans, humans_np, zombies):
    new_zombies = []
    humans_set = set(humans)

    if not zombies:
        return humans, zombies

    zombies_np = np.array(zombies, dtype=np.int32)
    targets_np = nearest_humans_for_zombies_gpu(zombies_np, humans_np)

    for i, zombie in enumerate(zombies):
        zx, zy = zombie
        tx = int(targets_np[i, 0])
        ty = int(targets_np[i, 1])

        if tx == -1 and ty == -1:
            new_zombies.append(zombie)
            continue

        target = (tx, ty)
        possible_moves = neighbors(grid, width, height, zx, zy)

        best_move = zombie
        best_dist = distance(zombie, target)

        for move in possible_moves:
            mx, my = move
            if grid[my][mx] == ZOMBIE:
                continue
            dist = distance(move, target)
            if dist < best_dist:
                best_dist = dist
                best_move = move

        old_x, old_y = zombie
        new_x, new_y = best_move

        if best_move != zombie:
            grid[old_y][old_x] = EMPTY

        if best_move in humans_set:
            humans_set.remove(best_move)

        grid[new_y][new_x] = ZOMBIE
        new_zombies.append((new_x, new_y))

    remaining_humans = list(humans_set)
    return remaining_humans, new_zombies


def print_grid(grid, step, humans, zombies, total_escaped):
    os.system("cls" if os.name == "nt" else "clear")
    print(
        f"Step {step:3d} | "
        f"Humans: \033[96m{len(humans):3d}\033[0m | "
        f"Zombies: \033[91m{len(zombies):3d}\033[0m | "
        f"Escaped: \033[93m{total_escaped:3d}\033[0m"
    )
    print()
    for row in grid:
        colored_row = [COLORS.get(cell, cell) for cell in row]
        print(" ".join(colored_row))
    print()
    print(
        "\033[96mH=human\033[0m  "
        "\033[91mZ=zombie\033[0m  "
        "\033[93mE=escaped\033[0m  "
        "\033[90m#=wall\033[0m  "
        "\033[37m.=empty\033[0m"
    )


def run_simulation(
    width=40,
    height=20,
    num_humans=35,
    num_zombies=4,
    num_walls=60,
    max_steps=150,
    delay=0.12,
    show=True,
    seed=None,
):
    if seed is not None:
        random.seed(seed)

    if width < 3 or height < 3:
        raise ValueError("width y height deben ser al menos 3.")

    grid = create_grid(width, height)

    total_cells = width * height
    occupied = num_walls + num_humans + num_zombies
    if occupied >= total_cells:
        raise ValueError("Hay mas agentes/muros que celdas disponibles.")

    place_random(grid, width, height, WALL, num_walls)
    humans = place_random(grid, width, height, HUMAN, num_humans, interior=True)
    zombies = place_random(grid, width, height, ZOMBIE, num_zombies)

    total_escaped = 0
    prev_pos = {}

    start_time = time.perf_counter()
    executed_steps = 0

    for step in range(max_steps):
        executed_steps = step

        if show:
            print_grid(grid, step, humans, zombies, total_escaped)
            time.sleep(delay)

        if not humans:
            break

        # --- Fase humanos (distancias en GPU) ---
        humans_np = np.array(humans, dtype=np.int32)
        zombies_np = np.array(zombies, dtype=np.int32)
        cell_dists = cell_distances_gpu(humans_np, zombies_np)

        humans, newly_escaped, prev_pos = move_humans(
            grid, width, height, humans, cell_dists, prev_pos
        )
        total_escaped += len(newly_escaped)

        # --- Fase zombis (objetivos en GPU) ---
        humans_np = np.array(humans, dtype=np.int32)
        humans, zombies = move_zombies_gpu(
            grid, width, height, humans, humans_np, zombies
        )

    end_time = time.perf_counter()
    elapsed = end_time - start_time

    if show:
        print_grid(grid, executed_steps, humans, zombies, total_escaped)

    return {
        "width": width,
        "height": height,
        "cells": width * height,
        "humans_initial": num_humans,
        "zombies_initial": num_zombies,
        "walls": num_walls,
        "max_steps": max_steps,
        "executed_steps": executed_steps + 1,
        "humans_remaining": len(humans),
        "zombies_final": len(zombies),
        "escaped": total_escaped,
        "time_seconds": elapsed,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulacion zombie 2D con ambas fases en GPU (Numba CUDA)."
    )
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--height", type=int, default=100)
    parser.add_argument("--humans", type=int, default=350)
    parser.add_argument("--zombies", type=int, default=40)
    parser.add_argument("--walls", type=int, default=200)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--delay", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--csv", type=str, default=None)
    return parser.parse_args()


def print_result(result):
    print("=== Simulation finished ===")
    for k in [
        "width", "height", "cells", "humans_initial", "zombies_initial",
        "walls", "max_steps", "executed_steps", "humans_remaining",
        "zombies_final", "escaped",
    ]:
        print(f"{k+':':18s}{result[k]}")
    print(f"{'time_seconds:':18s}{result['time_seconds']:.6f}")


def append_csv(path, result):
    fieldnames = [
        "width", "height", "cells", "humans_initial", "zombies_initial",
        "walls", "max_steps", "executed_steps", "humans_remaining",
        "zombies_final", "escaped", "time_seconds",
    ]
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)


def main():
    if os.name == "nt":
        os.system("")
    args = parse_args()
    result = run_simulation(
        width=args.width,
        height=args.height,
        num_humans=args.humans,
        num_zombies=args.zombies,
        num_walls=args.walls,
        max_steps=args.steps,
        delay=args.delay,
        show=args.show,
        seed=args.seed,
    )
    print_result(result)
    if args.csv is not None:
        append_csv(args.csv, result)


if __name__ == "__main__":
    main()
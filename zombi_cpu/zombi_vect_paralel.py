import argparse
import csv
import os
import random
import time

import numpy as np

from zombi_kernel import nearest_humans_for_zombies, propose_human_moves


EMPTY = "."
HUMAN = "H"
ZOMBIE = "Z"
WALL = "#"
ESCAPED = "E"

EMPTY_CODE = 0
HUMAN_CODE = 1
ZOMBIE_CODE = 2
WALL_CODE = 3
ESCAPED_CODE = 4

COLORS = {
    HUMAN: "\033[96mH\033[0m",
    ZOMBIE: "\033[91mZ\033[0m",
    ESCAPED: "\033[93mE\033[0m",
    WALL: "\033[90m#\033[0m",
    EMPTY: "\033[37m.\033[0m",
}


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


def positions_to_np(positions):
    if not positions:
        return np.empty((0, 2), dtype=np.int32)

    return np.ascontiguousarray(np.array(positions, dtype=np.int32))


def grid_to_codes(grid, width, height):
    codes = np.empty((height, width), dtype=np.int8)

    for y in range(height):
        for x in range(width):
            cell = grid[y][x]

            if cell == EMPTY:
                codes[y, x] = EMPTY_CODE
            elif cell == HUMAN:
                codes[y, x] = HUMAN_CODE
            elif cell == ZOMBIE:
                codes[y, x] = ZOMBIE_CODE
            elif cell == WALL:
                codes[y, x] = WALL_CODE
            else:
                codes[y, x] = ESCAPED_CODE

    return np.ascontiguousarray(codes)


def build_prev_array(humans, prev_pos):
    prevs = np.empty((len(humans), 2), dtype=np.int32)

    for i, human in enumerate(humans):
        prev = prev_pos.get(human)

        if prev is None:
            prevs[i, 0] = -1
            prevs[i, 1] = -1
        else:
            prevs[i, 0] = prev[0]
            prevs[i, 1] = prev[1]

    return np.ascontiguousarray(prevs)


def build_orders_array(num_humans):
    orders = np.empty((num_humans, 4), dtype=np.int32)

    base = [0, 1, 2, 3]

    for i in range(num_humans):
        current = base[:]
        random.shuffle(current)
        orders[i, 0] = current[0]
        orders[i, 1] = current[1]
        orders[i, 2] = current[2]
        orders[i, 3] = current[3]

    return np.ascontiguousarray(orders)


def neighbors(grid, width, height, x, y):
    result = []

    for nx, ny in [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]:
        if 0 <= nx < width and 0 <= ny < height and grid[ny][nx] != WALL:
            result.append((nx, ny))

    return result


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def is_border(x, y, width, height):
    return x == 0 or x == width - 1 or y == 0 or y == height - 1


def move_humans_parallel(grid, width, height, humans, zombies_np, prev_pos):
    if not humans:
        return humans, [], {}

    humans_np = positions_to_np(humans)
    prevs_np = build_prev_array(humans, prev_pos)
    orders_np = build_orders_array(len(humans))
    grid_codes = grid_to_codes(grid, width, height)

    proposals_np = propose_human_moves(
        humans_np,
        zombies_np,
        prevs_np,
        orders_np,
        grid_codes,
    )

    new_humans = []
    newly_escaped = []
    new_prev = {}

    for i, human in enumerate(humans):
        old_x, old_y = human

        new_x = int(proposals_np[i, 0])
        new_y = int(proposals_np[i, 1])

        if (new_x, new_y) != (old_x, old_y):
            if grid[new_y][new_x] not in (EMPTY, ESCAPED):
                new_x, new_y = old_x, old_y

        if (new_x, new_y) != (old_x, old_y):
            grid[old_y][old_x] = EMPTY

        if is_border(new_x, new_y, width, height):
            grid[new_y][new_x] = ESCAPED
            newly_escaped.append((new_x, new_y))
        else:
            grid[new_y][new_x] = HUMAN
            new_humans.append((new_x, new_y))
            new_prev[(new_x, new_y)] = (old_x, old_y)

    return new_humans, newly_escaped, new_prev


def move_zombies_parallel(grid, width, height, humans, humans_np, zombies):
    new_zombies = []
    humans_set = set(humans)

    if not zombies:
        return humans, zombies

    zombies_np = positions_to_np(zombies)

    targets_np = nearest_humans_for_zombies(
        zombies_np,
        humans_np,
    )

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
        raise ValueError("Hay más agentes/muros que celdas disponibles.")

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

        zombies_np = positions_to_np(zombies)

        humans, newly_escaped, prev_pos = move_humans_parallel(
            grid,
            width,
            height,
            humans,
            zombies_np,
            prev_pos,
        )

        total_escaped += len(newly_escaped)

        humans_np = positions_to_np(humans)

        humans, zombies = move_zombies_parallel(
            grid,
            width,
            height,
            humans,
            humans_np,
            zombies,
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
        description="Simulación zombie 2D con NumPy + Cython/OpenMP."
    )

    parser.add_argument("--width", "--w", type=int, default=100)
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
    print(f"width:            {result['width']}")
    print(f"height:           {result['height']}")
    print(f"cells:            {result['cells']}")
    print(f"humans_initial:   {result['humans_initial']}")
    print(f"zombies_initial:  {result['zombies_initial']}")
    print(f"walls:            {result['walls']}")
    print(f"max_steps:        {result['max_steps']}")
    print(f"executed_steps:   {result['executed_steps']}")
    print(f"humans_remaining: {result['humans_remaining']}")
    print(f"zombies_final:    {result['zombies_final']}")
    print(f"escaped:          {result['escaped']}")
    print(f"time_seconds:     {result['time_seconds']:.6f}")


def append_csv(path, result):
    fieldnames = [
        "width",
        "height",
        "cells",
        "humans_initial",
        "zombies_initial",
        "walls",
        "max_steps",
        "executed_steps",
        "humans_remaining",
        "zombies_final",
        "escaped",
        "time_seconds",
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
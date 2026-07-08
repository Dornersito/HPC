import argparse
import csv
import os
import random
import time

import numpy as np
import ray


EMPTY = "."
HUMAN = "H"
ZOMBIE = "Z"
WALL = "#"
ESCAPED = "E"

INF_DIST = np.int32(1 << 30)

# Tamano de bloque interno: acota el working set de las matrices de
# distancia (bloque x num_agentes) para que quepa en cache dentro de
# cada tarea Ray.
BLOCK = 64

COLORS = {
    HUMAN: "\033[96mH\033[0m",
    ZOMBIE: "\033[91mZ\033[0m",
    ESCAPED: "\033[93mE\033[0m",
    WALL: "\033[90m#\033[0m",
    EMPTY: "\033[37m.\033[0m",
}


@ray.remote
def cell_distances_task(humans_chunk, zombies_np):
    """Para cada humano del chunk, distancia Manhattan minima a un zombie
    desde su celda actual y sus 4 vecinas (mismas 5 columnas que la
    version GPU: [aqui, arriba, abajo, izquierda, derecha])."""
    num_humans = humans_chunk.shape[0]
    num_zombies = zombies_np.shape[0]
    out = np.empty((num_humans, 5), dtype=np.int32)

    zx = zombies_np[:, 0]
    zy = zombies_np[:, 1]

    # Buffers preasignados una sola vez: evita reasignar matrices
    # temporales por bloque y reduce el trafico a memoria.
    dx = np.empty((BLOCK, num_zombies), dtype=np.int32)
    dy = np.empty_like(dx)
    ax = np.empty_like(dx)
    ay = np.empty_like(dx)
    t = np.empty_like(dx)

    for start in range(0, num_humans, BLOCK):
        end = min(start + BLOCK, num_humans)
        n = end - start
        hx = humans_chunk[start:end, 0:1]
        hy = humans_chunk[start:end, 1:2]
        _dx, _dy, _ax, _ay, _t = dx[:n], dy[:n], ax[:n], ay[:n], t[:n]

        np.subtract(hx, zx, out=_dx)
        np.subtract(hy, zy, out=_dy)
        np.abs(_dx, out=_ax)
        np.abs(_dy, out=_ay)

        np.add(_ax, _ay, out=_t)
        out[start:end, 0] = _t.min(axis=1)

        np.subtract(_dy, 1, out=_t)
        np.abs(_t, out=_t)
        np.add(_t, _ax, out=_t)
        out[start:end, 1] = _t.min(axis=1)

        np.add(_dy, 1, out=_t)
        np.abs(_t, out=_t)
        np.add(_t, _ax, out=_t)
        out[start:end, 2] = _t.min(axis=1)

        np.subtract(_dx, 1, out=_t)
        np.abs(_t, out=_t)
        np.add(_t, _ay, out=_t)
        out[start:end, 3] = _t.min(axis=1)

        np.add(_dx, 1, out=_t)
        np.abs(_t, out=_t)
        np.add(_t, _ay, out=_t)
        out[start:end, 4] = _t.min(axis=1)

    return out


@ray.remote
def nearest_human_task(zombies_chunk, humans_np):
    """Para cada zombie del chunk, coordenadas del humano mas cercano."""
    num_zombies = zombies_chunk.shape[0]
    num_humans = humans_np.shape[0]
    targets = np.empty((num_zombies, 2), dtype=np.int32)

    hx = humans_np[:, 0]
    hy = humans_np[:, 1]

    d = np.empty((BLOCK, num_humans), dtype=np.int32)
    t = np.empty_like(d)

    for start in range(0, num_zombies, BLOCK):
        end = min(start + BLOCK, num_zombies)
        n = end - start
        zx = zombies_chunk[start:end, 0:1]
        zy = zombies_chunk[start:end, 1:2]
        _d, _t = d[:n], t[:n]

        np.subtract(zx, hx, out=_d)
        np.abs(_d, out=_d)
        np.subtract(zy, hy, out=_t)
        np.abs(_t, out=_t)
        np.add(_d, _t, out=_d)
        best = _d.argmin(axis=1)

        targets[start:end, 0] = humans_np[best, 0]
        targets[start:end, 1] = humans_np[best, 1]

    return targets


def split_chunks(array_np, num_chunks):
    num_chunks = max(1, min(num_chunks, array_np.shape[0]))
    return np.array_split(array_np, num_chunks)


def cell_distances_ray(humans_np, zombies_np, num_workers):
    num_humans = humans_np.shape[0]
    if num_humans == 0:
        return np.empty((0, 5), dtype=np.int32)

    if zombies_np.shape[0] == 0:
        return np.full((num_humans, 5), INF_DIST, dtype=np.int32)

    zombies_ref = ray.put(zombies_np)
    futures = [
        cell_distances_task.remote(chunk, zombies_ref)
        for chunk in split_chunks(humans_np, num_workers)
    ]
    return np.vstack(ray.get(futures))


def nearest_humans_for_zombies_ray(zombies_np, humans_np, num_workers):
    num_zombies = zombies_np.shape[0]
    if num_zombies == 0:
        return np.empty((0, 2), dtype=np.int32)

    if humans_np.shape[0] == 0:
        return np.full((num_zombies, 2), -1, dtype=np.int32)

    humans_ref = ray.put(humans_np)
    futures = [
        nearest_human_task.remote(chunk, humans_ref)
        for chunk in split_chunks(zombies_np, num_workers)
    ]
    return np.vstack(ray.get(futures))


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


def move_zombies_ray(grid, width, height, humans, humans_np, zombies, num_workers):
    new_zombies = []
    humans_set = set(humans)

    if not zombies:
        return humans, zombies

    zombies_np = np.array(zombies, dtype=np.int32)
    targets_np = nearest_humans_for_zombies_ray(zombies_np, humans_np, num_workers)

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
    num_workers=4,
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

        # --- Fase humanos (distancias en tareas Ray) ---
        humans_np = np.array(humans, dtype=np.int32)
        zombies_np = np.array(zombies, dtype=np.int32)
        cell_dists = cell_distances_ray(humans_np, zombies_np, num_workers)

        humans, newly_escaped, prev_pos = move_humans(
            grid, width, height, humans, cell_dists, prev_pos
        )
        total_escaped += len(newly_escaped)

        # --- Fase zombis (objetivos en tareas Ray) ---
        humans_np = np.array(humans, dtype=np.int32)
        humans, zombies = move_zombies_ray(
            grid, width, height, humans, humans_np, zombies, num_workers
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
        description="Simulacion zombie 2D con ambas fases distribuidas con Ray."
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
    parser.add_argument("--workers", type=int, default=4,
                        help="Numero de workers (CPUs) del cluster Ray local.")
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

    ray.init(
        num_cpus=args.workers,
        include_dashboard=False,
        ignore_reinit_error=True,
        logging_level="warning",
    )

    # Warmup: fuerza el arranque de los workers para no medirlo en la simulacion.
    dummy = np.zeros((args.workers, 2), dtype=np.int32)
    ray.get([nearest_human_task.remote(chunk, dummy)
             for chunk in split_chunks(dummy, args.workers)])

    try:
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
            num_workers=args.workers,
        )
    finally:
        ray.shutdown()

    print_result(result)
    if args.csv is not None:
        append_csv(args.csv, result)


if __name__ == "__main__":
    main()

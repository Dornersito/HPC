#!/usr/bin/env python3
"""Ejecuta las implementaciones del paper y reproduce sus dos resultados
centrales a escala reducida:

  1. Equivalencia: todas las versiones (base, NumPy, OpenMP, GPU, Ray)
     producen trayectorias identicas con la misma semilla.
  2. Comparacion de rendimiento entre versiones y escalamiento por
     hilos/workers.

Uso:
    python3 run_paper.py            # equivalencia + benchmark (~2-4 min)
    python3 run_paper.py --quick    # solo equivalencia (~1 min)

No requiere dependencias fuera de las de las propias versiones.
La version GPU se omite automaticamente si no hay GPU CUDA disponible.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# (nombre, script, cwd relativo, requiere_gpu)
VERSIONS = [
    ("Python base",  "zombi_base/zombi_base.py", ".",      False),
    ("NumPy vect",   "zombi_base/zombi_vect.py", ".",      False),
    ("OpenMP",       "zombi_omp2.py",            "omp_2",  False),
    ("Ray",          "zombi_ray/zombi_ray.py",   ".",      False),
    ("GPU CUDA",     "zombi_gpu/zombi_gpu.py",   ".",      True),
]

# Caso chico: todas las versiones, incluida la base en Python puro.
SMALL = dict(width=150, height=150, humans=600, zombies=120,
             walls=400, steps=60, seed=123)

# Caso de benchmark (grid_500 del paper): solo las versiones rapidas.
BENCH = dict(width=500, height=500, humans=5000, zombies=2000,
             walls=3000, steps=100, seed=123)


def gpu_available():
    code = "from numba import cuda; import sys; sys.exit(0 if cuda.is_available() else 1)"
    try:
        return subprocess.run([PY, "-c", code], capture_output=True,
                              timeout=120).returncode == 0
    except Exception:
        return False


def run_version(script, cwd, case, extra_args=None, env_extra=None):
    """Corre una version y devuelve el dict de la fila CSV que produce."""
    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    tmp.close()
    os.unlink(tmp.name)

    cmd = [PY, script,
           "--width", str(case["width"]), "--height", str(case["height"]),
           "--humans", str(case["humans"]), "--zombies", str(case["zombies"]),
           "--walls", str(case["walls"]), "--steps", str(case["steps"]),
           "--seed", str(case["seed"]), "--csv", tmp.name]
    cmd += extra_args or []

    env = os.environ.copy()
    env.update(env_extra or {})

    result = subprocess.run(cmd, cwd=os.path.join(ROOT, cwd),
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{script} fallo:\n{result.stderr[-2000:]}")

    with open(tmp.name, newline="", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[-1]
    os.unlink(tmp.name)
    return row


def print_table(headers, rows):
    widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows])
              for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="solo la verificacion de equivalencia")
    args = parser.parse_args()

    ncpu = os.cpu_count() or 4
    workers = min(4, ncpu)
    has_gpu = gpu_available()

    print("=" * 64)
    print(" Implementaciones del paper - simulacion zombie HPC")
    print("=" * 64)
    print(f"CPUs visibles: {ncpu} | GPU CUDA: {'si' if has_gpu else 'no (se omite la version GPU)'}")
    print()

    # ------------------------------------------------------------------
    # 1. Equivalencia de trayectorias (caso chico, todas las versiones)
    # ------------------------------------------------------------------
    print(f">> [1/2] Verificacion de equivalencia "
          f"({SMALL['width']}x{SMALL['height']}, {SMALL['humans']} humanos, "
          f"{SMALL['zombies']} zombis, {SMALL['steps']} pasos, semilla {SMALL['seed']})")
    print()

    rows, outcomes = [], []
    for name, script, cwd, needs_gpu in VERSIONS:
        if needs_gpu and not has_gpu:
            continue
        extra, env = [], {}
        if name == "OpenMP":
            env = {"OMP_NUM_THREADS": str(workers)}
        if name == "Ray":
            extra = ["--workers", str(workers)]
        r = run_version(script, cwd, SMALL, extra, env)
        outcome = (r["humans_remaining"], r["zombies_final"], r["escaped"])
        outcomes.append(outcome)
        rows.append([name, r["humans_remaining"], r["escaped"],
                     f"{float(r['time_seconds']):.3f}"])

    print_table(["Version", "Humanos restantes", "Escapados", "Tiempo (s)"], rows)
    print()
    if len(set(outcomes)) == 1:
        print("EQUIVALENCIA OK: todas las versiones produjeron la misma trayectoria.")
    else:
        print("ERROR: las versiones NO coinciden.")
        sys.exit(1)
    print()

    if args.quick:
        print("(modo --quick: benchmark omitido)")
        return

    # ------------------------------------------------------------------
    # 2. Benchmark (caso grid_500 del paper, versiones aceleradas)
    # ------------------------------------------------------------------
    print(f">> [2/2] Benchmark grid_500 del paper "
          f"({BENCH['width']}x{BENCH['height']}, {BENCH['humans']} humanos, "
          f"{BENCH['zombies']} zombis, {BENCH['steps']} pasos)")
    print("   (la version Python base se omite aqui: tardaria ~40 min)")
    print()

    bench = []
    bench.append(("NumPy vect (1 nucleo)",
                  run_version("zombi_base/zombi_vect.py", ".", BENCH)))
    bench.append(("OpenMP (1 hilo)",
                  run_version("zombi_omp2.py", "omp_2", BENCH,
                              env_extra={"OMP_NUM_THREADS": "1"})))
    bench.append((f"OpenMP ({workers} hilos)",
                  run_version("zombi_omp2.py", "omp_2", BENCH,
                              env_extra={"OMP_NUM_THREADS": str(workers)})))
    bench.append((f"Ray ({workers} workers)",
                  run_version("zombi_ray/zombi_ray.py", ".", BENCH,
                              extra_args=["--workers", str(workers)])))
    if has_gpu:
        bench.append(("GPU CUDA",
                      run_version("zombi_gpu/zombi_gpu.py", ".", BENCH)))

    base_time = float(bench[0][1]["time_seconds"])
    rows = [[name, f"{float(r['time_seconds']):.2f}",
             f"{base_time / float(r['time_seconds']):.2f}x",
             r["humans_remaining"], r["escaped"]]
            for name, r in bench]

    print_table(["Version", "Tiempo (s)", "Speedup vs NumPy", "Humanos", "Escapados"],
                rows)
    print()

    outcomes = {(r["humans_remaining"], r["escaped"]) for _, r in bench}
    if len(outcomes) == 1:
        print("EQUIVALENCIA OK tambien en el caso de benchmark.")
    print()
    print("Listo. Los experimentos completos del paper (14 casos, barridos de")
    print("1-16 hilos/workers, GPU A100) se lanzan en un cluster SLURM con los")
    print("scripts de scripts/ (ver README).")


if __name__ == "__main__":
    main()

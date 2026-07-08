#!/bin/bash
#SBATCH -J zombi_omp_threads
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o zombi_omp_heavy_threads-%j.out
#SBATCH -e zombi_omp_heavy_threads-%j.err

set -e

pwd
date
mkdir -p results

srun --container-workdir=${PWD} --container-name=cuda-12.0.0 bash <<'EOF'
set -e

ROOT="$PWD"

ENV=/home/edorner/micromamba/envs/kimi_stable
PY="$ENV/bin/python"

export PATH="$ENV/bin:$PATH"
export CONDA_PREFIX="$ENV"

export OMP_PROC_BIND=true
export OMP_PLACES=cores

PYTHON_FILE="zombi_vect_paralel.py"

RESULTS_CSV="$ROOT/results/patagon_omp_heavy_threads.csv"
TMP_CSV="$ROOT/results/tmp_patagon_omp_heavy_threads.csv"

rm -f "$RESULTS_CSV"
rm -f "$TMP_CSV"

echo "======================================"
echo " ZOMBI CPU OMP HEAVY THREAD SWEEP"
echo "======================================"
echo "CSV: $RESULTS_CSV"
echo

echo ">> Interprete: $PY"
"$PY" --version
echo ">> SLURM_CPUS_PER_TASK = ${SLURM_CPUS_PER_TASK}"
"$PY" -c "import os; print('>> nucleos visibles:', len(os.sched_getaffinity(0)))"

lscpu | grep -E "^Model name|^CPU\(s\)|^Thread|^Core|^Socket" || true

echo
echo ">> Compilador conda:"
which x86_64-conda-linux-gnu-cc || true
x86_64-conda-linux-gnu-cc --version || true

cd "$ROOT/zombi_cpu"

echo
echo ">> Compilando kernel Cython/OpenMP si hace falta..."
"$PY" -c "import zombi_kernel" 2>/dev/null || "$PY" setup.py build_ext --inplace

append_with_metadata () {
    EXPERIMENT_NAME="$1"
    THREADS="$2"
    TMP="$3"
    OUT="$4"

    "$PY" - "$EXPERIMENT_NAME" "$THREADS" "$TMP" "$OUT" <<'PYCODE'
import csv
import os
import sys

experiment = sys.argv[1]
threads = int(sys.argv[2])
tmp_path = sys.argv[3]
out_path = sys.argv[4]

with open(tmp_path, "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    fieldnames = reader.fieldnames

if not rows:
    raise RuntimeError(f"No rows found in temporary CSV: {tmp_path}")

new_fieldnames = ["experiment", "omp_threads"] + fieldnames
file_exists = os.path.exists(out_path)

with open(out_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=new_fieldnames)

    if not file_exists:
        writer.writeheader()

    for row in rows:
        new_row = {
            "experiment": experiment,
            "omp_threads": threads,
        }
        new_row.update(row)
        writer.writerow(new_row)
PYCODE
}

run_case () {
    EXPERIMENT_NAME="$1"
    THREADS="$2"
    WIDTH="$3"
    HEIGHT="$4"
    HUMANS="$5"
    ZOMBIES="$6"
    WALLS="$7"
    STEPS="$8"
    SEED="$9"

    export OMP_NUM_THREADS="$THREADS"

    rm -f "$TMP_CSV"

    echo
    echo "--------------------------------------"
    echo "Experiment: $EXPERIMENT_NAME"
    echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
    echo "width=$WIDTH height=$HEIGHT humans=$HUMANS zombies=$ZOMBIES walls=$WALLS steps=$STEPS seed=$SEED"
    echo "Start: $(date)"
    echo "--------------------------------------"

    START=$(date +%s)

    "$PY" "$PYTHON_FILE" \
        --width "$WIDTH" \
        --height "$HEIGHT" \
        --humans "$HUMANS" \
        --zombies "$ZOMBIES" \
        --walls "$WALLS" \
        --steps "$STEPS" \
        --seed "$SEED" \
        --csv "$TMP_CSV"

    append_with_metadata "$EXPERIMENT_NAME" "$THREADS" "$TMP_CSV" "$RESULTS_CSV"

    END=$(date +%s)
    echo "End: $(date)"
    echo "Elapsed wall time: $((END - START)) seconds"
}

SEED=123
STEPS=100

for THREADS in 1 2 3 4
do
    echo
    echo "======================================"
    echo " RUNNING HEAVY EXPERIMENTS WITH ${THREADS} THREADS"
    echo "======================================"

    echo
    echo "========== EXPERIMENTO 1: GRILLA CRECIENTE =========="

    run_case "grid_500" "$THREADS" \
        500 500 \
        5000 2000 \
        3000 "$STEPS" "$SEED"

    run_case "grid_750" "$THREADS" \
        750 750 \
        10000 3500 \
        6000 "$STEPS" "$SEED"

    run_case "grid_1000" "$THREADS" \
        1000 1000 \
        15000 5000 \
        10000 "$STEPS" "$SEED"

    run_case "grid_1250" "$THREADS" \
        1250 1250 \
        20000 7000 \
        15000 "$STEPS" "$SEED"

    echo
    echo "========== EXPERIMENTO 2: HUMANOS CRECIENTES =========="

    run_case "humans_5000" "$THREADS" \
        1000 1000 \
        5000 5000 \
        10000 "$STEPS" "$SEED"

    run_case "humans_10000" "$THREADS" \
        1000 1000 \
        10000 5000 \
        10000 "$STEPS" "$SEED"

    run_case "humans_15000" "$THREADS" \
        1000 1000 \
        15000 5000 \
        10000 "$STEPS" "$SEED"

    run_case "humans_25000" "$THREADS" \
        1000 1000 \
        25000 5000 \
        10000 "$STEPS" "$SEED"

    run_case "humans_35000" "$THREADS" \
        1000 1000 \
        35000 5000 \
        10000 "$STEPS" "$SEED"

    echo
    echo "========== EXPERIMENTO 3: ZOMBIS CRECIENTES =========="

    run_case "zombies_1000" "$THREADS" \
        1000 1000 \
        15000 1000 \
        10000 "$STEPS" "$SEED"

    run_case "zombies_2500" "$THREADS" \
        1000 1000 \
        15000 2500 \
        10000 "$STEPS" "$SEED"

    run_case "zombies_5000" "$THREADS" \
        1000 1000 \
        15000 5000 \
        10000 "$STEPS" "$SEED"

    run_case "zombies_8000" "$THREADS" \
        1000 1000 \
        15000 8000 \
        10000 "$STEPS" "$SEED"

    run_case "zombies_12000" "$THREADS" \
        1000 1000 \
        15000 12000 \
        10000 "$STEPS" "$SEED"
done

rm -f "$TMP_CSV"

echo
echo "======================================"
echo "CPU OMP heavy thread sweep finished"
echo "Results saved in: $RESULTS_CSV"
echo "======================================"
EOF
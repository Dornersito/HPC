#!/bin/bash
#SBATCH -J zombi_omp
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH -o zombi_omp_heavy-%j.out
#SBATCH -e zombi_omp_heavy-%j.err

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

RESULTS_CSV="$ROOT/results/patagon_omp_benchmark_heavy.csv"
rm -f "$RESULTS_CSV"

echo "======================================"
echo " ZOMBI CPU OMP HEAVY BENCHMARK"
echo "======================================"
echo "CSV: $RESULTS_CSV"
echo

echo ">> Interprete: $PY"
"$PY" --version
echo ">> SLURM_CPUS_PER_TASK = ${SLURM_CPUS_PER_TASK}"
echo ">> OMP_NUM_THREADS     = ${OMP_NUM_THREADS}"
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

run_case () {
    LABEL="$1"
    WIDTH="$2"
    HEIGHT="$3"
    HUMANS="$4"
    ZOMBIES="$5"
    WALLS="$6"
    STEPS="$7"
    SEED="$8"

    echo
    echo "--------------------------------------"
    echo "Case: $LABEL"
    echo "width=$WIDTH height=$HEIGHT humans=$HUMANS zombies=$ZOMBIES walls=$WALLS steps=$STEPS seed=$SEED"
    echo "Start: $(date)"
    echo "--------------------------------------"

    START=$(date +%s)

    "$PY" zombi_vect_paralel.py \
        --width "$WIDTH" \
        --height "$HEIGHT" \
        --humans "$HUMANS" \
        --zombies "$ZOMBIES" \
        --walls "$WALLS" \
        --steps "$STEPS" \
        --seed "$SEED" \
        --csv "$RESULTS_CSV"

    END=$(date +%s)
    echo "End: $(date)"
    echo "Elapsed wall time: $((END - START)) seconds"
}

SEED=123
STEPS=100

echo
echo "========== EXPERIMENTO 1: GRILLA CRECIENTE =========="

run_case "grid_500"  500  500   5000   2000   3000  "$STEPS" "$SEED"
run_case "grid_750"  750  750  10000   3500   6000  "$STEPS" "$SEED"
run_case "grid_1000" 1000 1000 15000   5000  10000  "$STEPS" "$SEED"
run_case "grid_1250" 1250 1250 20000   7000  15000  "$STEPS" "$SEED"

echo
echo "========== EXPERIMENTO 2: HUMANOS CRECIENTES =========="

run_case "humans_5000"  1000 1000  5000  5000 10000 "$STEPS" "$SEED"
run_case "humans_10000" 1000 1000 10000  5000 10000 "$STEPS" "$SEED"
run_case "humans_15000" 1000 1000 15000  5000 10000 "$STEPS" "$SEED"
run_case "humans_25000" 1000 1000 25000  5000 10000 "$STEPS" "$SEED"
run_case "humans_35000" 1000 1000 35000  5000 10000 "$STEPS" "$SEED"

echo
echo "========== EXPERIMENTO 3: ZOMBIS CRECIENTES =========="

run_case "zombies_1000"  1000 1000 15000  1000 10000 "$STEPS" "$SEED"
run_case "zombies_2500"  1000 1000 15000  2500 10000 "$STEPS" "$SEED"
run_case "zombies_5000"  1000 1000 15000  5000 10000 "$STEPS" "$SEED"
run_case "zombies_8000"  1000 1000 15000  8000 10000 "$STEPS" "$SEED"
run_case "zombies_12000" 1000 1000 15000 12000 10000 "$STEPS" "$SEED"

echo
echo "======================================"
echo "CPU OMP heavy benchmark finished"
echo "Results saved in: $RESULTS_CSV"
echo "======================================"
EOF
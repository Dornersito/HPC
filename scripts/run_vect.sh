#!/bin/bash
#SBATCH -J zombi_vect
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -o zombi_vect_heavy-%j.out
#SBATCH -e zombi_vect_heavy-%j.err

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
export OMP_NUM_THREADS=1

RESULTS_CSV="$ROOT/results/patagon_vect_benchmark_heavy.csv"
rm -f "$RESULTS_CSV"

echo "======================================"
echo " ZOMBI NUMPY VECT (BASE) HEAVY BENCHMARK"
echo "======================================"
echo "CSV: $RESULTS_CSV"
echo

echo ">> Interprete: $PY"
"$PY" --version
"$PY" -c "import numpy; print('>> numpy', numpy.__version__)"

lscpu | grep -E "^Model name|^CPU\(s\)" || true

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

    "$PY" zombi_base/zombi_vect.py \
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
echo "NumPy vect (base) heavy benchmark finished"
echo "Results saved in: $RESULTS_CSV"
echo "======================================"
EOF

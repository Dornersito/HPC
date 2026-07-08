#!/bin/bash
#SBATCH -J zombi_gpu
#SBATCH --partition=AI
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH -o zombi_gpu_heavy-%j.out
#SBATCH -e zombi_gpu_heavy-%j.err

set -e

pwd
date
mkdir -p results

srun --container-workdir=${PWD} --container-name=cuda-12.0.0 bash <<'EOF'
set -e

ENV=/home/edorner/micromamba/envs/kimi_stable
PY="$ENV/bin/python"

RESULTS_CSV="$PWD/results/patagon_gpu_benchmark_heavy.csv"
rm -f "$RESULTS_CSV"

echo "======================================"
echo " ZOMBI GPU HEAVY BENCHMARK"
echo "======================================"
echo "CSV: $RESULTS_CSV"
echo

nvidia-smi
echo ">> Interprete: $PY"
"$PY" --version
"$PY" -c "import numpy, numba; from numba import cuda; print('numpy', numpy.__version__, '| numba', numba.__version__, '| gpu', cuda.is_available())"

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

    "$PY" zombi_gpu/zombi_gpu.py \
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
echo "GPU heavy benchmark finished"
echo "Results saved in: $RESULTS_CSV"
echo "======================================"
EOF
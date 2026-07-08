#!/bin/bash
#SBATCH -J zombi_energy_gpu
#SBATCH --partition=AI
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH -o zombi_energy_gpu-%j.out
#SBATCH -e zombi_energy_gpu-%j.err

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

RESULTS_CSV="$ROOT/results/patagon_energy_gpu.csv"
TMP_CSV="$ROOT/results/tmp_energy_gpu.csv"

rm -f "$RESULTS_CSV" "$TMP_CSV"

echo "======================================"
echo " ZOMBI ENERGY BENCHMARK: NUMBA GPU (A100)"
echo "======================================"
echo "CSV: $RESULTS_CSV"
echo

nvidia-smi
echo ">> Interprete: $PY"
"$PY" --version
"$PY" -c "import numpy, numba; from numba import cuda; print('numpy', numpy.__version__, '| numba', numba.__version__, '| gpu', cuda.is_available())"

echo
echo ">> total_energy_consumption soportado por el driver:"
nvidia-smi --query-gpu=total_energy_consumption --format=csv,noheader || echo "   (no soportado, se usara muestreo de power.draw)"

MEASURE="$PY $ROOT/scripts/measure_energy.py"
REPEAT=3
SEED=123
STEPS=100

run_case () {
    CASE="$1"; WIDTH="$2"; HEIGHT="$3"; HUMANS="$4"; ZOMBIES="$5"; WALLS="$6"

    echo
    echo "-------- Caso: $CASE --------"
    $MEASURE --version gpu --case "$CASE" --config "na" \
        --energy-csv "$RESULTS_CSV" --result-csv "$TMP_CSV" --repeat "$REPEAT" \
        -- "$PY" "$ROOT/zombi_gpu/zombi_gpu.py" \
            --width "$WIDTH" --height "$HEIGHT" --humans "$HUMANS" --zombies "$ZOMBIES" \
            --walls "$WALLS" --steps "$STEPS" --seed "$SEED" --csv "$TMP_CSV"
}

# Mismos 4 casos "extremos" que run_energy_cpu.sh (Tabla II del paper).
run_case "grid_500"      500  500   5000  2000 3000
run_case "grid_1000"     1000 1000 15000  5000 10000
run_case "humans_35000"  1000 1000 35000  5000 10000
run_case "zombies_12000" 1000 1000 15000 12000 10000

rm -f "$TMP_CSV"

echo
echo "======================================"
echo "Energy benchmark (GPU) finished"
echo "Results saved in: $RESULTS_CSV"
echo "======================================"
EOF

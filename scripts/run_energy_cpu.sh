#!/bin/bash
#SBATCH -J zombi_energy_cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o zombi_energy_cpu-%j.out
#SBATCH -e zombi_energy_cpu-%j.err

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

RESULTS_CSV="$ROOT/results/patagon_energy_cpu.csv"
TMP_CSV="$ROOT/results/tmp_energy_cpu.csv"

rm -f "$RESULTS_CSV" "$TMP_CSV"

echo "======================================"
echo " ZOMBI ENERGY BENCHMARK: RAY vs OMP2 (CPU)"
echo "======================================"
echo "CSV: $RESULTS_CSV"
echo

echo ">> Interprete: $PY"
"$PY" --version
echo ">> SLURM_CPUS_PER_TASK = ${SLURM_CPUS_PER_TASK}"
"$PY" -c "import os; print('>> nucleos visibles:', len(os.sched_getaffinity(0)))"
lscpu | grep -E "^Model name|^CPU\(s\)|^Thread|^Core|^Socket" || true

echo
echo ">> Fuente de energia CPU disponible:"
ls /sys/class/powercap/ 2>/dev/null || echo "   (sin /sys/class/powercap)"
ls /sys/class/hwmon/*/name 2>/dev/null | xargs -r -n1 cat 2>/dev/null | sort -u || true

echo
echo ">> Verificando Ray (instala si falta)..."
"$PY" -c "import ray" 2>/dev/null || "$PY" -m pip install "ray>=2.9"

cd "$ROOT/omp_2"
echo ">> Compilando kernel Cython/OpenMP si hace falta..."
"$PY" -c "import zombi_kernel2" 2>/dev/null || "$PY" setup.py build_ext --inplace
cd "$ROOT"

MEASURE="$PY $ROOT/scripts/measure_energy.py"
REPEAT=3
SEED=123
STEPS=100

# Casos "extremos" de la Tabla II del paper (grid_500, grid_1000,
# humans_35000, zombies_12000), con la mejor configuracion de cada version
# (Ray-8, OMP2-16) segun la Fig. de escalabilidad Ray vs OpenMP.
run_pair () {
    CASE="$1"; WIDTH="$2"; HEIGHT="$3"; HUMANS="$4"; ZOMBIES="$5"; WALLS="$6"

    echo
    echo "-------- Caso: $CASE --------"

    echo ">> Ray (8 workers)"
    export OMP_NUM_THREADS=1
    export RAY_DISABLE_IMPORT_WARNING=1
    $MEASURE --version ray --case "$CASE" --config "workers=8" \
        --energy-csv "$RESULTS_CSV" --result-csv "$TMP_CSV" --repeat "$REPEAT" \
        -- "$PY" "$ROOT/zombi_ray/zombi_ray.py" \
            --width "$WIDTH" --height "$HEIGHT" --humans "$HUMANS" --zombies "$ZOMBIES" \
            --walls "$WALLS" --steps "$STEPS" --seed "$SEED" --workers 8 --csv "$TMP_CSV"

    echo ">> OMP2 (16 hilos)"
    export OMP_PROC_BIND=true
    export OMP_PLACES=cores
    export OMP_NUM_THREADS=16
    $MEASURE --version omp2 --case "$CASE" --config "threads=16" \
        --energy-csv "$RESULTS_CSV" --result-csv "$TMP_CSV" --repeat "$REPEAT" \
        -- "$PY" "$ROOT/omp_2/zombi_omp2.py" \
            --width "$WIDTH" --height "$HEIGHT" --humans "$HUMANS" --zombies "$ZOMBIES" \
            --walls "$WALLS" --steps "$STEPS" --seed "$SEED" --csv "$TMP_CSV"
}

run_pair "grid_500"     500  500   5000  2000 3000
run_pair "grid_1000"    1000 1000 15000  5000 10000
run_pair "humans_35000" 1000 1000 35000  5000 10000
run_pair "zombies_12000" 1000 1000 15000 12000 10000

rm -f "$TMP_CSV"

echo
echo "======================================"
echo "Energy benchmark (CPU) finished"
echo "Results saved in: $RESULTS_CSV"
echo "======================================"
EOF

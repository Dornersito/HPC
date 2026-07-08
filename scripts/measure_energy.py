#!/usr/bin/env python3
"""Envoltorio generico que corre una simulacion (ray/omp2/gpu) y mide su
consumo energetico, agregando una fila a un CSV de comparacion.

CPU: energia de paquete (+ dram si esta disponible) via powercap RAPL
(/sys/class/powercap) o, si no existe, via el driver amd_energy (hwmon).
Ambos son contadores acumulativos en microjoules -> se lee antes/despues
y se resta (RAPL puede resetear el contador; se corrige con
max_energy_range_uj).

GPU: primero intenta el contador acumulativo de NVML
(nvidia-smi --query-gpu=total_energy_consumption, soportado desde Volta).
Si el driver no lo soporta, cae a muestrear power.draw cada
--gpu-power-interval segundos e integra por trapecios.

Si ninguna fuente esta disponible (p.ej. sysfs no montado dentro del
contenedor), la fila igual se guarda con los campos de energia vacios en
vez de fallar el benchmark.

Uso:
    measure_energy.py --version ray --case grid_1000 --config workers=8 \\
        --energy-csv results/patagon_energy_cpu.csv \\
        --result-csv /tmp/ray_grid_1000.csv \\
        --repeat 3 \\
        -- python zombi_ray/zombi_ray.py --width 1000 --height 1000 \\
           --humans 15000 --zombies 5000 --walls 10000 --steps 100 \\
           --seed 123 --workers 8 --csv /tmp/ray_grid_1000.csv
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import threading
import time

RESULT_FIELDS = [
    "width", "height", "cells", "humans_initial", "zombies_initial",
    "walls", "max_steps", "executed_steps", "humans_remaining",
    "zombies_final", "escaped",
]

ENERGY_FIELDS = [
    "version", "case", "config", "repeat",
    *RESULT_FIELDS,
    "sim_time_seconds", "wrapper_wall_time_s",
    "cpu_energy_j", "cpu_energy_source", "cpu_avg_power_w",
    "gpu_energy_j", "gpu_energy_source", "gpu_avg_power_w",
    "total_energy_j", "energy_per_step_j",
]


def read_rapl_domains():
    """Lee los dominios top-level de powercap (paquetes/socket), ignorando
    subzonas anidadas como intel-rapl:0:0 (core) o intel-rapl:0:1 (dram),
    que ya estan incluidas en el total del paquete."""
    domains = {}
    for energy_path in glob.glob("/sys/class/powercap/*/energy_uj"):
        domain_dir = os.path.dirname(energy_path)
        base = os.path.basename(domain_dir)
        if base.count(":") > 1:
            continue
        try:
            with open(energy_path) as f:
                energy_uj = int(f.read().strip())
        except (OSError, ValueError):
            continue
        max_range = None
        range_path = os.path.join(domain_dir, "max_energy_range_uj")
        try:
            with open(range_path) as f:
                max_range = int(f.read().strip())
        except (OSError, ValueError):
            pass
        domains[domain_dir] = (energy_uj, max_range)
    return domains or None


def read_hwmon_amd_energy():
    """Fallback para AMD EPYC cuando powercap no expone amd-rapl: el
    driver amd_energy publica contadores energyN_input (uJ) por hwmon."""
    total = 0
    found = False
    for name_path in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            with open(name_path) as f:
                name = f.read().strip()
        except OSError:
            continue
        if name != "amd_energy":
            continue
        hwmon_dir = os.path.dirname(name_path)
        for energy_path in glob.glob(os.path.join(hwmon_dir, "energy*_input")):
            try:
                with open(energy_path) as f:
                    total += int(f.read().strip())
                found = True
            except (OSError, ValueError):
                continue
    return total if found else None


def read_cpu_energy_snapshot():
    """Devuelve (fuente, dato) donde dato es lo que necesita el calculo de
    delta correspondiente a esa fuente (dict de dominios RAPL, o int para
    hwmon), o (None, None) si no hay ninguna fuente legible."""
    domains = read_rapl_domains()
    if domains is not None:
        return "rapl", domains
    hwmon_total = read_hwmon_amd_energy()
    if hwmon_total is not None:
        return "amd_energy", hwmon_total
    return None, None


def cpu_energy_delta_joules(source, before, after):
    if source == "rapl":
        total_uj = 0
        for domain_dir, (e_before, max_range) in before.items():
            if domain_dir not in after:
                continue
            e_after, _ = after[domain_dir]
            delta = e_after - e_before
            if delta < 0:
                if max_range:
                    delta += max_range
                else:
                    continue
            total_uj += delta
        return total_uj / 1e6
    if source == "amd_energy":
        delta = after - before
        return delta / 1e6 if delta >= 0 else None
    return None


def nvidia_smi_query(field):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.strip().splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        return None


def read_gpu_energy_mj():
    lines = nvidia_smi_query("total_energy_consumption")
    if not lines:
        return None
    try:
        return sum(float(x) for x in lines)
    except ValueError:
        return None


class GpuPowerSampler:
    """Fallback si el driver no soporta total_energy_consumption: integra
    power.draw muestreado por trapecios."""

    def __init__(self, interval):
        self.interval = interval
        self._stop = threading.Event()
        self._samples = []
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            lines = nvidia_smi_query("power.draw")
            if lines:
                try:
                    watts = sum(float(x) for x in lines)
                    self._samples.append((t, watts))
                except ValueError:
                    pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop_and_energy_joules(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2 * self.interval + 1)
        if len(self._samples) < 2:
            return None
        energy = 0.0
        for (t0, p0), (t1, p1) in zip(self._samples, self._samples[1:]):
            energy += (p0 + p1) / 2.0 * (t1 - t0)
        return energy


def read_last_result_row(result_csv):
    with open(result_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No hay filas en {result_csv}")
    return rows[-1]


def append_energy_row(energy_csv, row):
    file_exists = os.path.exists(energy_csv)
    os.makedirs(os.path.dirname(energy_csv) or ".", exist_ok=True)
    with open(energy_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ENERGY_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_once(args, command, repeat_idx):
    gpu_before_mj = read_gpu_energy_mj()
    gpu_sampler = None
    if gpu_before_mj is None and nvidia_smi_query("power.draw") is not None:
        gpu_sampler = GpuPowerSampler(args.gpu_power_interval)

    cpu_source, cpu_before = read_cpu_energy_snapshot()
    if gpu_sampler:
        gpu_sampler.start()

    t0 = time.perf_counter()
    subprocess.run(command, check=True)
    wrapper_wall_time_s = time.perf_counter() - t0

    _, cpu_after = read_cpu_energy_snapshot()
    cpu_energy_j = None
    if cpu_source is not None:
        cpu_energy_j = cpu_energy_delta_joules(cpu_source, cpu_before, cpu_after)

    gpu_energy_j = None
    gpu_source = None
    if gpu_sampler:
        gpu_energy_j = gpu_sampler.stop_and_energy_joules()
        gpu_source = "sampled_power_draw" if gpu_energy_j is not None else None
    else:
        gpu_after_mj = read_gpu_energy_mj()
        if gpu_before_mj is not None and gpu_after_mj is not None:
            gpu_energy_j = (gpu_after_mj - gpu_before_mj) / 1000.0
            gpu_source = "nvml_total_energy_consumption"

    result = read_last_result_row(args.result_csv)
    executed_steps = int(result["executed_steps"])

    total_energy_j = None
    if cpu_energy_j is not None or gpu_energy_j is not None:
        total_energy_j = (cpu_energy_j or 0.0) + (gpu_energy_j or 0.0)

    row = {
        "version": args.version,
        "case": args.case,
        "config": args.config,
        "repeat": repeat_idx,
        **{k: result[k] for k in RESULT_FIELDS},
        "sim_time_seconds": result["time_seconds"],
        "wrapper_wall_time_s": f"{wrapper_wall_time_s:.6f}",
        "cpu_energy_j": f"{cpu_energy_j:.3f}" if cpu_energy_j is not None else "",
        "cpu_energy_source": cpu_source or "",
        "cpu_avg_power_w": f"{cpu_energy_j / wrapper_wall_time_s:.3f}" if cpu_energy_j is not None else "",
        "gpu_energy_j": f"{gpu_energy_j:.3f}" if gpu_energy_j is not None else "",
        "gpu_energy_source": gpu_source or "",
        "gpu_avg_power_w": f"{gpu_energy_j / wrapper_wall_time_s:.3f}" if gpu_energy_j is not None else "",
        "total_energy_j": f"{total_energy_j:.3f}" if total_energy_j is not None else "",
        "energy_per_step_j": f"{total_energy_j / executed_steps:.4f}" if total_energy_j is not None and executed_steps else "",
    }
    append_energy_row(args.energy_csv, row)

    print(
        f">> [{args.version} | {args.case} | {args.config} | repeat {repeat_idx}] "
        f"wall={wrapper_wall_time_s:.2f}s "
        f"cpu={row['cpu_energy_j'] or 'NA'}J({cpu_source or 'NA'}) "
        f"gpu={row['gpu_energy_j'] or 'NA'}J({gpu_source or 'NA'})"
    )


def parse_args():
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        own_args = sys.argv[1:idx]
        command = sys.argv[idx + 1:]
    else:
        own_args = sys.argv[1:]
        command = []

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=["ray", "omp2", "gpu"])
    parser.add_argument("--case", required=True, help="Nombre del caso, p.ej. grid_1000")
    parser.add_argument("--config", default="", help="p.ej. workers=8, threads=16, na")
    parser.add_argument("--repeat", type=int, default=1, help="Numero de repeticiones")
    parser.add_argument("--energy-csv", required=True, dest="energy_csv")
    parser.add_argument("--result-csv", required=True, dest="result_csv",
                         help="Ruta --csv que usa el comando envuelto; se lee tras cada corrida")
    parser.add_argument("--gpu-power-interval", type=float, default=0.2, dest="gpu_power_interval")
    args = parser.parse_args(own_args)

    if not command:
        parser.error("falta el comando a ejecutar despues de '--'")

    return args, command


def main():
    args, command = parse_args()
    for repeat_idx in range(1, args.repeat + 1):
        if os.path.exists(args.result_csv):
            os.remove(args.result_csv)
        run_once(args, command, repeat_idx)


if __name__ == "__main__":
    main()

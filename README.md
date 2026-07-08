# Apocalipsis vectorizado: simulación zombie con herramientas de HPC

Simulación basada en agentes de una "infección zombie" sobre una grilla 2D,
llevada desde Python puro hasta cinco implementaciones aceleradas con las
herramientas centrales de la computación de alto rendimiento: vectorización
(NumPy), paralelismo de memoria compartida (Cython/OpenMP), GPU (Numba CUDA)
y computación distribuida (Ray). Los benchmarks de escala se ejecutaron en el
supercomputador **Patagón** (UACh) mediante SLURM.

**Regla del juego**: los humanos huyen hacia los bordes del mapa maximizando
la distancia Manhattan a su zombie más cercano; los zombis persiguen al humano
más cercano y lo infectan si lo alcanzan; los muros bloquean el paso.

**Propiedad clave**: las cinco implementaciones producen **trayectorias
idénticas** con la misma semilla (mismos infectados, mismos escapados),
independiente del número de hilos/workers. Esto permite compararlas por
tiempo sabiendo que computan exactamente la misma simulación.

## Estructura del repositorio

```
zombi_base/    zombi_base.py   version base (Python puro, referencia)
               zombi_vect.py   version vectorizada con NumPy
omp_2/         zombi_omp2.py   version Cython/OpenMP (kernel fusionado)
               zombi_kernel2.pyx, setup.py
zombi_gpu/     zombi_gpu.py    version GPU (Numba CUDA, 1 hilo por agente)
zombi_ray/     zombi_ray.py    version distribuida (Ray, chunks + object store)
zombi_cpu/     version OpenMP anterior (histórica, no usada en el paper)
scripts/       jobs SLURM para reproducir los benchmarks en Patagón
results/       CSVs de los benchmarks ya ejecutados en Patagón
Dockerfile     imagen con el entorno completo
```

## Inicio rápido con Docker (recomendado)

Requisitos: Docker. Para la versión GPU además: GPU NVIDIA +
[nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
(opcional — sin GPU todo lo demás funciona igual).

```bash
# construir la imagen (~5-10 min la primera vez; base CUDA ~4 GB)
docker build -t zombi-hpc .

# ejecutar las implementaciones del paper (equivalencia + benchmark, ~2-4 min)
docker run --rm zombi-hpc

# lo mismo pero con GPU NVIDIA (agrega la versión CUDA a las tablas)
docker run --rm --gpus all zombi-hpc

# solo la verificación de equivalencia (~30 s)
docker run --rm zombi-hpc python3 run_paper.py --quick

# sesión interactiva dentro del contenedor
docker run --rm -it zombi-hpc bash
```

La salida de `run_paper.py` muestra dos tablas: la verificación de que todas
las versiones producen la misma trayectoria, y la comparación de tiempos y
speedups sobre el caso `grid_500` del paper (500×500, 5000 humanos, 2000
zombis, 100 pasos, semilla 123).

## Instalación nativa (sin Docker)

Requisitos: Python ≥ 3.10, gcc con soporte OpenMP. Para la versión GPU:
GPU NVIDIA con CUDA 11.2+.

```bash
pip install "numpy>=1.26" "cython>=3.0" setuptools "numba>=0.59" "ray>=2.9"

# compilar el kernel Cython/OpenMP
cd omp_2 && python3 setup.py build_ext --inplace && cd ..

# ejecutar todo
python3 run_paper.py
```

## Ejecutar una versión individual

Todas las versiones comparten la misma interfaz de línea de comandos:

```bash
python3 zombi_ray/zombi_ray.py --width 500 --height 500 \
    --humans 5000 --zombies 2000 --walls 3000 \
    --steps 100 --seed 123 --workers 4 [--csv salida.csv]
```

Flags específicas: `--workers N` (solo Ray); la versión OpenMP toma los hilos
de la variable de entorno `OMP_NUM_THREADS`; la versión OMP debe ejecutarse
desde `omp_2/` (importa el kernel compilado en ese directorio).

### Modo visual

Cualquier versión puede mostrar la simulación animada en la terminal:

```bash
python3 zombi_ray/zombi_ray.py --show --width 40 --height 20 \
    --humans 30 --zombies 5 --walls 50 --steps 80 --delay 0.15 --seed 123
```

(H = humano, Z = zombie, E = escapado, # = muro. Usar grillas chicas; el
tiempo reportado con `--show` incluye las pausas de animación.)

## Reproducir los benchmarks del paper en un cluster SLURM

Los experimentos completos (14 casos: grillas de 500² a 1250², 5 000–35 000
humanos, 1 000–12 000 zombis; barridos de 1–16 hilos/workers; GPU A100)
se lanzan con los scripts de `scripts/`, escritos para Patagón
(contenedor `cuda-12.0.0` vía pyxis; ajustar rutas de entorno si se usa
otro cluster):

```bash
sbatch scripts/run_omp2.sh    # barrido OpenMP 1-16 hilos      (partición cpu)
sbatch scripts/run_ray.sh     # barrido Ray 1-16 workers        (partición cpu)
sbatch scripts/run_gpu.sh     # versión GPU                     (partición AI)
sbatch scripts/run_vect.sh    # base NumPy en los casos pesados (partición cpu)
```

Cada job escribe su CSV en `results/`. Los CSVs de las corridas originales
del paper ya están incluidos en ese directorio.

## Resultados principales (Patagón)

| Configuración | grid_1000 | zombis_12000 | humanos_35000 |
|---|---|---|---|
| OpenMP, 16 hilos | 9.4 s | 13.4 s | 21.7 s |
| Ray, 8 workers | 11.3 s | 22.8 s | 27.3 s |
| GPU A100 | 9.2 s | 10.2 s | 20.4 s |

- OpenMP escala hasta **5.8×** con 16 hilos (y ~8× en el caso más pesado).
- Ray rinde ~2× más **por núcleo** (kernels SIMD de NumPy) pero se satura
  antes por el costo de orquestación entre procesos.
- La GPU domina cuando crece el término paralelo H×Z (hasta **1.31×** sobre
  la mejor CPU) y empata cuando domina el piso secuencial — la ley de Amdahl
  medida en hardware real.

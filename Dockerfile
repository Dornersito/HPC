# Simulacion zombie HPC - imagen con las 5 implementaciones del paper
# (Python base, NumPy, Cython/OpenMP, Numba CUDA, Ray).
#
# Base CUDA 12 (misma version que el contenedor usado en Patagon): la
# imagen funciona igual en maquinas SIN GPU (la version GPU simplemente
# se omite); con GPU NVIDIA, ejecutar con `--gpus all`.

FROM nvidia/cuda:12.0.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    RAY_DISABLE_IMPORT_WARNING=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

# Dependencias de las implementaciones
RUN pip3 install --no-cache-dir \
        "numpy>=1.26" \
        "cython>=3.0" \
        "setuptools>=68" \
        "numba>=0.59" \
        "ray>=2.9"

WORKDIR /app
COPY . .

# Compila el kernel Cython/OpenMP dentro de la imagen
RUN cd omp_2 && python3 setup.py build_ext --inplace

# Por defecto: ejecuta las implementaciones del paper (equivalencia +
# benchmark). Sobreescribir con cualquier comando, p. ej.:
#   docker run --rm -it zombi-hpc bash
CMD ["python3", "run_paper.py"]

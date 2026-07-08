import numpy as np

cimport numpy as cnp
from cython.parallel cimport prange


def cell_distances(cnp.int32_t[:, ::1] humans, cnp.int32_t[:, ::1] zombies):
    """Para cada humano, distancia Manhattan minima a un zombie desde su
    celda actual y sus 4 vecinas, en UNA sola pasada sobre los zombies.

    Mismo algoritmo que cell_distances_task de la version Ray y que
    cell_distances_kernel de la version CUDA: columnas
    [aqui, arriba, abajo, izquierda, derecha].
    """
    cdef Py_ssize_t num_humans = humans.shape[0]
    cdef Py_ssize_t num_zombies = zombies.shape[0]

    out_np = np.empty((num_humans, 5), dtype=np.int32)
    cdef cnp.int32_t[:, ::1] out = out_np

    cdef Py_ssize_t i, j
    cdef int hx, hy, dx, dy
    cdef int ax, ay, axl, axr, ayu, ayd
    cdef int b0, b1, b2, b3, b4, d

    for i in prange(num_humans, nogil=True, schedule="static"):
        hx = humans[i, 0]
        hy = humans[i, 1]

        b0 = 1 << 30
        b1 = 1 << 30
        b2 = 1 << 30
        b3 = 1 << 30
        b4 = 1 << 30

        for j in range(num_zombies):
            dx = hx - zombies[j, 0]
            dy = hy - zombies[j, 1]

            ax = -dx if dx < 0 else dx
            ay = -dy if dy < 0 else dy

            ayu = dy - 1
            ayu = -ayu if ayu < 0 else ayu
            ayd = dy + 1
            ayd = -ayd if ayd < 0 else ayd
            axl = dx - 1
            axl = -axl if axl < 0 else axl
            axr = dx + 1
            axr = -axr if axr < 0 else axr

            d = ax + ay
            b0 = d if d < b0 else b0
            d = ax + ayu
            b1 = d if d < b1 else b1
            d = ax + ayd
            b2 = d if d < b2 else b2
            d = axl + ay
            b3 = d if d < b3 else b3
            d = axr + ay
            b4 = d if d < b4 else b4

        out[i, 0] = b0
        out[i, 1] = b1
        out[i, 2] = b2
        out[i, 3] = b3
        out[i, 4] = b4

    return out_np


def nearest_humans_for_zombies(cnp.int32_t[:, ::1] zombies, cnp.int32_t[:, ::1] humans):
    """Para cada zombie, coordenadas del humano mas cercano (una pasada).

    Mismo algoritmo que nearest_human_task de la version Ray y que
    nearest_human_kernel de la version CUDA.
    """
    cdef Py_ssize_t num_zombies = zombies.shape[0]
    cdef Py_ssize_t num_humans = humans.shape[0]

    out_np = np.empty((num_zombies, 2), dtype=np.int32)
    cdef cnp.int32_t[:, ::1] out = out_np

    cdef Py_ssize_t i, j
    cdef int zx, zy, dx, dy, d, best, bx, by

    for i in prange(num_zombies, nogil=True, schedule="static"):
        zx = zombies[i, 0]
        zy = zombies[i, 1]

        bx = humans[0, 0]
        by = humans[0, 1]
        dx = zx - bx
        dy = zy - by
        best = (-dx if dx < 0 else dx) + (-dy if dy < 0 else dy)

        for j in range(1, num_humans):
            dx = zx - humans[j, 0]
            dy = zy - humans[j, 1]
            d = (-dx if dx < 0 else dx) + (-dy if dy < 0 else dy)
            if d < best:
                best = d
                bx = humans[j, 0]
                by = humans[j, 1]

        out[i, 0] = bx
        out[i, 1] = by

    return out_np

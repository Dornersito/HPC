# zombi_kernel.pyx

# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: nonecheck=False

from cython.parallel cimport prange
import numpy as np
cimport numpy as np


DEF EMPTY_CODE = 0
DEF HUMAN_CODE = 1
DEF ZOMBIE_CODE = 2
DEF WALL_CODE = 3
DEF ESCAPED_CODE = 4
DEF INF_DIST = 2147483647


cdef inline int iabs_int(int x) noexcept nogil:
    if x < 0:
        return -x
    return x


cdef inline int manhattan(int x1, int y1, int x2, int y2) noexcept nogil:
    return iabs_int(x1 - x2) + iabs_int(y1 - y2)


cdef int nearest_zombie_dist(
    int x,
    int y,
    np.int32_t[:, ::1] zombies,
    Py_ssize_t num_zombies,
) noexcept nogil:
    cdef Py_ssize_t j
    cdef int zx, zy
    cdef int dist
    cdef int best_dist

    if num_zombies == 0:
        return INF_DIST

    zx = zombies[0, 0]
    zy = zombies[0, 1]
    best_dist = manhattan(x, y, zx, zy)

    for j in range(1, num_zombies):
        zx = zombies[j, 0]
        zy = zombies[j, 1]

        dist = manhattan(x, y, zx, zy)

        if dist < best_dist:
            best_dist = dist

    return best_dist


def nearest_humans_for_zombies(
    np.ndarray[np.int32_t, ndim=2, mode="c"] zombies not None,
    np.ndarray[np.int32_t, ndim=2, mode="c"] humans not None,
):
    cdef Py_ssize_t num_zombies = zombies.shape[0]
    cdef Py_ssize_t num_humans = humans.shape[0]

    cdef np.ndarray[np.int32_t, ndim=2, mode="c"] targets = np.empty(
        (num_zombies, 2),
        dtype=np.int32,
    )

    cdef np.int32_t[:, ::1] z_view = zombies
    cdef np.int32_t[:, ::1] h_view = humans
    cdef np.int32_t[:, ::1] t_view = targets

    cdef Py_ssize_t i, j
    cdef int zx, zy
    cdef int hx, hy
    cdef int best_x, best_y
    cdef int dist, best_dist

    if num_humans == 0:
        targets[:, 0] = -1
        targets[:, 1] = -1
        return targets

    for i in prange(num_zombies, nogil=True, schedule="static"):
        zx = z_view[i, 0]
        zy = z_view[i, 1]

        best_x = h_view[0, 0]
        best_y = h_view[0, 1]
        best_dist = manhattan(zx, zy, best_x, best_y)

        for j in range(1, num_humans):
            hx = h_view[j, 0]
            hy = h_view[j, 1]

            dist = manhattan(zx, zy, hx, hy)

            if dist < best_dist:
                best_dist = dist
                best_x = hx
                best_y = hy

        t_view[i, 0] = best_x
        t_view[i, 1] = best_y

    return targets


def propose_human_moves(
    np.ndarray[np.int32_t, ndim=2, mode="c"] humans not None,
    np.ndarray[np.int32_t, ndim=2, mode="c"] zombies not None,
    np.ndarray[np.int32_t, ndim=2, mode="c"] prevs not None,
    np.ndarray[np.int32_t, ndim=2, mode="c"] orders not None,
    np.ndarray[np.int8_t, ndim=2, mode="c"] grid not None,
):
    cdef Py_ssize_t num_humans = humans.shape[0]
    cdef Py_ssize_t num_zombies = zombies.shape[0]

    cdef int height = grid.shape[0]
    cdef int width = grid.shape[1]

    cdef np.ndarray[np.int32_t, ndim=2, mode="c"] proposals = np.empty(
        (num_humans, 2),
        dtype=np.int32,
    )

    cdef np.int32_t[:, ::1] h_view = humans
    cdef np.int32_t[:, ::1] z_view = zombies
    cdef np.int32_t[:, ::1] p_view = prevs
    cdef np.int32_t[:, ::1] o_view = orders
    cdef np.int32_t[:, ::1] out_view = proposals
    cdef np.int8_t[:, ::1] g_view = grid

    cdef Py_ssize_t i
    cdef int hx, hy
    cdef int prev_x, prev_y
    cdef int best_x, best_y
    cdef int best_dist
    cdef int nx, ny
    cdef int dist
    cdef int k, d
    cdef int cell

    for i in prange(num_humans, nogil=True, schedule="static"):
        hx = h_view[i, 0]
        hy = h_view[i, 1]

        prev_x = p_view[i, 0]
        prev_y = p_view[i, 1]

        best_x = hx
        best_y = hy
        best_dist = nearest_zombie_dist(hx, hy, z_view, num_zombies)

        # Primera pasada: evita volver a la posición anterior.
        for k in range(4):
            d = o_view[i, k]

            if d == 0:
                nx = hx
                ny = hy - 1
            elif d == 1:
                nx = hx
                ny = hy + 1
            elif d == 2:
                nx = hx - 1
                ny = hy
            else:
                nx = hx + 1
                ny = hy

            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue

            cell = g_view[ny, nx]

            if cell != EMPTY_CODE and cell != ESCAPED_CODE:
                continue

            if nx == prev_x and ny == prev_y:
                continue

            dist = nearest_zombie_dist(nx, ny, z_view, num_zombies)

            if dist > best_dist:
                best_dist = dist
                best_x = nx
                best_y = ny

        # Segunda pasada: permite volver atrás solo si no encontró mejora.
        if best_x == hx and best_y == hy:
            for k in range(4):
                d = o_view[i, k]

                if d == 0:
                    nx = hx
                    ny = hy - 1
                elif d == 1:
                    nx = hx
                    ny = hy + 1
                elif d == 2:
                    nx = hx - 1
                    ny = hy
                else:
                    nx = hx + 1
                    ny = hy

                if nx < 0 or nx >= width or ny < 0 or ny >= height:
                    continue

                cell = g_view[ny, nx]

                if cell != EMPTY_CODE and cell != ESCAPED_CODE:
                    continue

                dist = nearest_zombie_dist(nx, ny, z_view, num_zombies)

                if dist > best_dist:
                    best_dist = dist
                    best_x = nx
                    best_y = ny

        out_view[i, 0] = best_x
        out_view[i, 1] = best_y

    return proposals
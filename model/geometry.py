import numpy as np
from sklearn.neighbors import NearestNeighbors


def compute_median_neighbor_distance(coords, k=6):
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    distances, _ = nbrs.kneighbors(coords)
    return np.median(distances[:, 1:])


def point_to_hex(x, y, L):
    q = (2.0 / 3.0 * x) / L
    r = (-1.0 / 3.0 * x + np.sqrt(3) / 3.0 * y) / L
    return q, r


def hex_round(q, r):
    x, z = q, r
    y = -x - z

    rx, ry, rz = round(x), round(y), round(z)
    dx, dy, dz = abs(rx - x), abs(ry - y), abs(rz - z)

    if dx > dy and dx > dz:
        rx = -ry - rz
    elif dy > dz:
        ry = -rx - rz
    else:
        rz = -rx - ry

    return int(rx), int(rz)


def hex_to_point(q, r, L):
    x = L * (1.5 * q)
    y = L * (np.sqrt(3) * (r + q / 2.0))
    return x, y

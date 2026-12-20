"""Pixel neighbourhoods, 4-/8-adjacency and connected components (from scratch)."""
from collections import deque

import numpy as np

N4_OFFSETS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ND_OFFSETS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
N8_OFFSETS = N4_OFFSETS + ND_OFFSETS


def neighbourhood(img, x, y, size=3):
    """size x size block centred on (x, y) (row x, column y), clipped at the border."""
    r = size // 2
    return img[max(x - r, 0):x + r + 1, max(y - r, 0):y + r + 1]


def neighbours(x, y, shape, kind=4):
    """Coordinates of N4(p) or N8(p) that lie inside the image."""
    offs = N4_OFFSETS if kind == 4 else N8_OFFSETS
    h, w = shape
    return [(x + dx, y + dy) for dx, dy in offs if 0 <= x + dx < h and 0 <= y + dy < w]


def connected_components(binary, connectivity=4):
    """Label foreground (True) pixels with BFS.  Two foreground pixels p, q are
    connected if a path of 4-adjacent (or 8-adjacent) foreground pixels joins them.
    Returns (labels, number_of_components)."""
    binary = np.asarray(binary, dtype=bool)
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    offs = N4_OFFSETS if connectivity == 4 else N8_OFFSETS
    current = 0
    for sx, sy in zip(*np.nonzero(binary)):
        if labels[sx, sy]:
            continue
        current += 1
        labels[sx, sy] = current
        q = deque([(sx, sy)])
        while q:
            x, y = q.popleft()
            for dx, dy in offs:
                nx, ny = x + dx, y + dy
                if 0 <= nx < h and 0 <= ny < w and binary[nx, ny] and not labels[nx, ny]:
                    labels[nx, ny] = current
                    q.append((nx, ny))
    return labels, current


def local_stats(img, x, y, size=5):
    blk = neighbourhood(img, x, y, size).astype(np.float64)
    return {"mean": blk.mean(), "std": blk.std(), "min": blk.min(), "max": blk.max()}

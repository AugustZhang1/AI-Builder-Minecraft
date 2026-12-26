"""Exact mesh -> block tests. Pure geometry on triangle arrays (n, 3, 3), no Minecraft.

A vertical line is sent through every column of cells and crossed with the triangles once; a cell is
solid if its centre lies between an entry and an exit. That needs one line per column instead of one
ray per cell, uses 64-bit floats, and decides points on a shared edge the same way for both of its
triangles, so a closed mesh never leaks.

Three rules on top of "the centre is inside" keep what the design asks for:
- A face exactly on block centres (a 3-wide box centred on a block edge has two) counts as solid on the
  side away from the design's middle and as air on the other. So a box keeps its size and a 1-block wall
  does not vanish, both sides of a design match, and a box right on its middle grows by a block instead
  of losing one. A curved surface that only touches a centre adds no single-block nub.
- Walls and plates at least half a block thick, and rods at least 0.8 thick, that pass between the centres
  are kept as one block instead of vanishing or getting holes (see lost_cells). Only a slanted rod about a
  block thick can still have a gap.
- A column that a face the wrong way round leaves open is filled between every other pair of crossings.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse

NUDGE = 1e-3         # how far the sample points sit from the exact centres, so that no face goes through them
NUB = 0.4            # a surface that touches a centre must also reach this far to both sides, or it is a nub
MIN_THICK = 0.5      # shortest way through a wall or rod (blocks) that is kept when it passes between the centres
MAX_LOST = 1.42      # a round rod up to 1.41 thick can pass between four centres
CHUNK = 2_000_000    # candidate (triangle, column) pairs tested at once: caps the memory

FULL = np.ones((3, 3, 3), dtype=bool)


def _edge_lines(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The edges p -> q as lines (a, b, c, tie): a * x + b * y + c is the signed area on their side, and
    tie is its sign for a point exactly on the line. Each edge is worked out from its smaller end, so the
    two triangles that share it get exactly opposite answers; a point on it counts as moved a hair to +x."""
    swap = (q[:, 0] < p[:, 0]) | ((q[:, 0] == p[:, 0]) & (q[:, 1] < p[:, 1]))
    lo, hi = np.where(swap[:, None], q, p), np.where(swap[:, None], p, q)
    dx, dy = hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]
    flip = np.where(swap, -1.0, 1.0)
    tie = np.where(dy != 0, -np.sign(dy), np.sign(dx)) * 1e-300
    return -dy * flip, dx * flip, (dy * lo[:, 0] - dx * lo[:, 1]) * flip, tie * flip


class Columns:
    """The crossings of a mesh with the vertical lines at xs x ys (sorted 1-D arrays)."""

    def __init__(self, tris: np.ndarray, xs: np.ndarray, ys: np.ndarray):
        self.shape = (len(xs), len(ys))
        cols: list[np.ndarray] = []
        heights: list[np.ndarray] = []
        steps: list[np.ndarray] = []
        if len(tris) and len(xs) and len(ys):
            lo, hi = tris.min(axis=1), tris.max(axis=1)
            i0, i1 = np.searchsorted(xs, lo[:, 0], "left"), np.searchsorted(xs, hi[:, 0], "right")
            j0, j1 = np.searchsorted(ys, lo[:, 1], "left"), np.searchsorted(ys, hi[:, 1], "right")
            used = np.nonzero((i1 > i0) & (j1 > j0))[0]
            tris, i0, j0, nj = tris[used], i0[used], j0[used], (j1 - j0)[used]
            count = (i1[used] - i0) * nj
            lines = [_edge_lines(tris[:, e, :2], tris[:, (e + 1) % 3, :2]) for e in range(3)]
            ends = np.cumsum(count)
            start = 0
            while start < len(tris):  # a few triangles at a time, so the candidate pairs stay few
                base = ends[start - 1] if start else 0
                stop = max(start + 1, int(np.searchsorted(ends, base + CHUNK, "right")))
                n = count[start:stop]
                t = np.repeat(np.arange(start, stop), n)
                k = np.arange(len(t)) - np.repeat(ends[start:stop] - n - base, n)
                di, dj = np.divmod(k, nj[t])
                i, j = i0[t] + di, j0[t] + dj
                x, y = xs[i], ys[j]
                sides = []
                for a, b, c, tie in lines:
                    side = a[t] * x + b[t] * y + c[t]
                    sides.append(np.where(side == 0, tie[t], side))
                up = (sides[0] > 0) & (sides[1] > 0) & (sides[2] > 0)
                hit = up | ((sides[0] < 0) & (sides[1] < 0) & (sides[2] < 0))
                ab, bc, ca = (side[hit] for side in sides)
                corners = tris[t[hit], :, 2]
                z = (bc * corners[:, 0] + ca * corners[:, 1] + ab * corners[:, 2]) / (ab + bc + ca)
                cols.append(i[hit] * len(ys) + j[hit])
                heights.append(z)
                steps.append(np.where(up[hit], -1, 1))  # going up: a face looking down is an entry
                start = stop
        col = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
        z = np.concatenate(heights) if heights else np.zeros(0)
        step = np.concatenate(steps) if steps else np.zeros(0, dtype=np.int64)
        order = np.lexsort((z, col))
        self.col, self.z, self.step = col[order], z[order], step[order]
        self._close()

    def _close(self) -> None:
        """Makes the steps of every column add up to 0. Where they don't, a face is the wrong way round or
        missing: its crossings then count as in, out, in, out... and an odd last one not at all."""
        if len(self.col) == 0:
            return
        starts = np.flatnonzero(np.append(True, self.col[1:] != self.col[:-1]))
        counts = np.diff(np.append(starts, len(self.col)))
        wrong = np.repeat(np.add.reduceat(self.step, starts) != 0, counts)
        if wrong.any():
            place = np.arange(len(self.col)) - np.repeat(starts, counts)  # 0, 1, 2... in each column
            alone = (place % 2 == 0) & (place == np.repeat(counts, counts) - 1)
            self.step = np.where(wrong, np.where(alone, 0, 1 - 2 * (place % 2)), self.step)

    def _depth(self) -> np.ndarray:
        """How many solids each point just above a crossing is inside of (0 = outside)."""
        return np.cumsum(self.step)

    def fill(self, zs: np.ndarray) -> np.ndarray:
        """Whether each point xs x ys x zs is inside, as a bool array of that shape."""
        nz = len(zs)
        k = np.searchsorted(zs, self.z, "right")
        change = np.zeros(self.shape[0] * self.shape[1] * (nz + 1), dtype=np.int16)
        np.add.at(change, self.col * (nz + 1) + k, self.step.astype(np.int16))
        change = change.reshape(*self.shape, nz + 1)[:, :, :nz]
        return np.cumsum(change, axis=2, dtype=np.int16) != 0

    def inside(self, i: np.ndarray, j: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Whether the points (xs[i], ys[j], z) are inside."""
        if len(self.col) == 0 or len(z) == 0:
            return np.zeros(len(z), dtype=bool)
        col = i * self.shape[1] + j
        low = min(self.z[0], self.z.min(), z.min()) - 1.0
        span = max(self.z.max(), z.max()) - low + 1.0
        n = np.searchsorted(self.col * span + (self.z - low), col * span + (z - low), "left")
        prev = np.maximum(n - 1, 0)
        return (n > 0) & (self.col[prev] == col) & (self._depth()[prev] != 0)

    def intervals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(column, bottom, top) of every solid stretch."""
        depth = self._depth()
        if len(depth) == 0:
            return self.col, self.z, self.z
        prev = np.zeros_like(depth)
        prev[1:] = np.where(self.col[1:] == self.col[:-1], depth[:-1], 0)
        enter, leave = (prev == 0) & (depth != 0), (prev != 0) & (depth == 0)
        return self.col[enter], self.z[enter], self.z[leave]


def contains(tris: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Whether each point is inside the mesh. Fast for points on a grid (few different x and y)."""
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    xs, i = np.unique(pts[:, 0], return_inverse=True)
    ys, j = np.unique(pts[:, 1], return_inverse=True)
    return Columns(tris, xs, ys).inside(i.ravel(), j.ravel(), pts[:, 2])


def middle(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The planes a design is mirrored about, as x and y; from side to side an axis whose 0 is in the
    central half of the design was built around 0 (a figure with a staff on one side), otherwise it is
    the centre. Heights have no mirror plane: infinity, so every z counts as below it."""
    centre, quarter = (lo + hi) / 2, (hi - lo) / 4
    mid = np.where(np.abs(centre) <= quarter, 0.0, centre)
    mid[2] = np.inf
    return mid


def samples(lo: int, hi: int, mid: float, offset: float = 0.5) -> np.ndarray:
    """Sample coordinates of the cells lo .. hi - 1 on one axis, nudged toward the design's middle."""
    c = np.arange(lo, hi) + offset
    return c + np.where(c <= mid, NUDGE, -NUDGE)


def solid_cells(tris: np.ndarray, lo: np.ndarray, hi: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """The cells (integer corners lo <= cell < hi) whose centre is inside the mesh, as a bool array."""
    xs, ys, zs = (samples(int(lo[a]), int(hi[a]), mid[a]) for a in range(3))
    cols = Columns(tris, xs, ys)
    solid = cols.fill(zs)
    _drop_nubs(solid, tris, cols, (xs, ys, zs), lo)
    return solid


def _drop_nubs(solid: np.ndarray, tris: np.ndarray, cols: Columns, samples: tuple, lo: np.ndarray) -> None:
    """Clear the cells that are solid only because a curved surface touches their centre: at a circle's
    4 outermost points that would add a lone block."""
    xs, ys, zs = samples
    # The same sample points on the other side of the centres: cells that change have a face on the centre.
    mx, my, mz = (2 * (np.arange(len(s)) + lo[a] + 0.5) - s for a, s in enumerate(samples))
    ties = np.argwhere(solid & ~Columns(tris, mx, my).fill(mz))
    if len(ties) == 0:
        return
    i, j, k = ties.T
    # Only the columns with ties matter, so test their own coordinates.
    ux, ui = np.unique(i, return_inverse=True)
    uy, uj = np.unique(j, return_inverse=True)

    def side(dx: float, dy: float) -> np.ndarray:
        return Columns(tris, xs[ux] + dx, ys[uy] + dy).inside(ui.ravel(), uj.ravel(), zs[k])

    nub = ~(side(NUB, 0) | side(-NUB, 0)) | ~(side(0, NUB) | side(0, -NUB))
    nub |= ~(cols.inside(i, j, zs[k] + NUB) | cols.inside(i, j, zs[k] - NUB))
    solid[tuple(ties[nub].T)] = False


def lost_cells(tris: np.ndarray, solid: np.ndarray, lo: np.ndarray, mid: np.ndarray,
               min_thick: float = MIN_THICK) -> np.ndarray:
    """Cells to add to solid (from solid_cells) for walls, plates and rods that pass between the cell
    centres. Only whole features and the gaps in them count: the edges of a solid shape also have cells
    that are partly full, but those all touch the shape's own blocks."""
    cells = _between_centres(tris, solid, lo, mid, min_thick)
    if not cells.any() or not solid.any():
        return cells
    groups, touches, joins = _groups(cells, solid)
    keep = cells & ~touches[groups]
    if joins.any():
        # Two pieces of one body, like a slanted rod that passes some of the centres, are joined; two
        # bodies close together, like the pillars of a colonnade, are not.
        spots = np.argwhere(joins[groups]) + lo
        for body in _bodies(tris):
            a, b = np.floor(body.min(axis=(0, 1))).astype(int), np.ceil(body.max(axis=(0, 1))).astype(int)
            a, b = np.maximum(a, lo), np.minimum(np.maximum(b, a + 1), lo + solid.shape)
            if not np.all((spots >= a) & (spots < b), axis=1).any():
                continue
            own = solid_cells(body, a, b, mid)
            cells = _between_centres(body, own, a, mid, min_thick)
            if cells.any() and own.any():
                groups, _, joins = _groups(cells, own)
                keep[tuple(slice(i, j) for i, j in zip(a - lo, b - lo))] |= joins[groups]
    return keep & ~solid


def _between_centres(tris: np.ndarray, solid: np.ndarray, lo: np.ndarray, mid: np.ndarray,
                     min_thick: float) -> np.ndarray:
    """The cells that hold a part of the mesh between the cell centres. Lines at quarter blocks run through
    it along all three axes; a stretch of it that is min_thick to MAX_LOST long and has no solid cell on
    its way gives one cell, the one with most of it."""
    shape = np.array(solid.shape)
    keep = np.zeros(solid.shape, dtype=bool)
    dropped = np.zeros(solid.shape, dtype=bool)
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        turned = tris[:, :, [a, b, axis]]  # a cyclic change of axes keeps the triangles' orientation
        # How many solid cells there are before each cell, along the axis: (a, b, axis + 1).
        before = np.zeros((shape[a], shape[b], shape[axis] + 1), dtype=np.int32)
        np.cumsum(solid.transpose(a, b, axis), axis=2, out=before[:, :, 1:])
        for offset in (0.25, 0.75):  # both lines of a cell together meet every rod along a or b
            us, vs = (samples(int(lo[d]), int(lo[d] + shape[d]), mid[d], offset) for d in (a, b))
            col, z0, z1 = Columns(turned, us, vs).intervals()
            short = (z1 - z0 >= min_thick - NUDGE) & (z1 - z0 <= MAX_LOST)
            col, z0, z1 = col[short], z0[short] - lo[axis], z1[short] - lo[axis]
            first = np.clip(np.floor(z0 + NUDGE).astype(int), 0, shape[axis] - 1)
            last = np.clip(np.ceil(z1 - NUDGE).astype(int) - 1, first, shape[axis] - 1)
            i, j = np.divmod(col, len(vs))
            lost = before[i, j, last + 1] == before[i, j, first]
            i, j, z0, z1, first, last = (v[lost] for v in (i, j, z0, z1, first, last))
            edge = first + 1.0  # the block border inside the stretch, if it has one
            low, high = edge - z0, z1 - edge
            tie = np.abs(low - high) <= NUDGE  # goes to the side away from the middle, like in solid_cells
            pick = np.where(np.where(tie, edge + lo[axis] <= mid[axis], low > high), first, last)
            pick = np.where(last - first == 1, pick, (first + last) // 2)  # one cell, or three with a full one
            cell = np.zeros((len(i), 3), dtype=int)
            cell[:, a], cell[:, b] = i, j
            for value, chosen, mask in ((pick, slice(None), keep), (first, first != pick, dropped), (last, last != pick, dropped)):
                cell[:, axis] = value
                mask[tuple(cell[chosen].T)] = True
    return keep & ~dropped & ~solid


def _groups(cells: np.ndarray, solid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The groups of touching cells: their numbers as a grid (0 = none), and for each number whether all
    its cells touch the solid ones, and whether it joins two separate pieces of those."""
    groups, n = ndimage.label(cells, structure=FULL)
    pieces, _ = ndimage.label(solid, structure=FULL)
    group = groups[cells]
    highest = ndimage.maximum_filter(pieces, footprint=FULL)[cells]
    lowest = ndimage.minimum_filter(np.where(solid, pieces, np.iinfo(pieces.dtype).max), footprint=FULL)[cells]
    high, low = np.zeros(n + 1, dtype=pieces.dtype), np.full(n + 1, np.iinfo(pieces.dtype).max)
    np.maximum.at(high, group, highest)
    np.minimum.at(low, group, lowest)
    touches = np.ones(n + 1, dtype=bool)
    touches[group[highest == 0]] = False
    return groups, touches, (high > 0) & (low < high)


def _bodies(tris: np.ndarray) -> list[np.ndarray]:
    """The triangles of each body: those that hang together by shared corners."""
    corners = np.ascontiguousarray(tris.reshape(-1, 3) + 0.0)  # + 0.0: -0.0 is 0.0 too
    _, ids = np.unique(corners.view([("", corners.dtype)] * 3).ravel(), return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = np.concatenate([ids[:, :2], ids[:, 1:]])
    links = sparse.coo_matrix((np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])), shape=(ids.max() + 1,) * 2)
    body = sparse.csgraph.connected_components(links, directed=False)[1][ids[:, 0]]
    order = np.argsort(body, kind="stable")
    return np.split(tris[order], np.flatnonzero(np.diff(body[order])) + 1)

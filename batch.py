"""Pure geometry for screen-space particle lasso selection."""
import numpy as np


def lasso_ids(ids, xyz, polygon, *, axes, slice_index, scope, depth, dims,
              offset, scale, viewport, visible_ids=None):
    """Return IDs within a polygon of canvas coordinates, in input order.

    `axes` gives the horizontal, vertical and normal dimensions as XYZ
    indices. `viewport` is canvas width and height in screen pixels. For
    slice/slab, `depth` is the slab's neighboring planes on either side
    (ignored for single-slice mode). Tomogram mode projects all depths.
    Visible mode uses explicit IDs from the rendered overlay, with no slab
    restriction. The polygon still encloses particle centres, not ring edges.
    Only centers inside both the volume and the viewport can be selected.
    Self-intersecting lassos use odd-even filling; edges belong to the lasso.
    """
    ids = np.asarray(ids)
    xyz = np.asarray(xyz, dtype=float)
    dims = np.asarray(dims, dtype=float)
    a, b, normal = axes
    if tuple(sorted((a, b, normal))) != (0, 1, 2):
        raise ValueError("Plane axes must be a permutation of XYZ.")
    if scope not in {"visible", "slice", "slab", "tomogram"}:
        raise ValueError("Lasso scope must be visible, slice, slab, or tomogram.")
    if scope == "visible" and visible_ids is None:
        raise ValueError("Visible scope requires rendered particle IDs.")
    if ids.ndim == 1 and not len(ids) and not xyz.size:
        xyz = xyz.reshape((0, 3))
    if ids.ndim != 1 or xyz.shape != (len(ids), 3):
        raise ValueError("Pass one particle ID per XYZ coordinate.")
    if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
        raise ValueError("Volume XYZ dimensions must be finite and positive.")
    width, height = viewport
    ox, oy = offset
    view = (width, height, ox, oy, scale)
    if not np.isfinite(view).all() or min(width, height, scale) <= 0:
        raise ValueError("Lasso requires a finite, non-empty canvas projection.")
    eligible = np.all((xyz >= -.5) & (xyz < dims-.5), axis=1)
    if scope == "visible":
        eligible &= np.fromiter((i in visible_ids for i in ids),dtype=bool,count=len(ids))
    elif scope != "tomogram":
        if not np.isfinite(slice_index):
            raise ValueError("Slice index must be finite.")
        extent = 0.50001
        if scope == "slab":
            if not np.isfinite(depth) or depth < 0:
                raise ValueError("Slab depth must be non-negative and finite.")
            extent += depth
        eligible &= np.abs(xyz[:, normal] - slice_index) <= extent

    ix = np.flatnonzero(eligible)
    x = ox + (xyz[ix, a] + .5) * scale
    y = oy + (xyz[ix, b] + .5) * scale
    return screen_lasso_ids(ids[ix],np.column_stack([x,y]),polygon,viewport)


def screen_lasso_ids(ids,xy,polygon,viewport):
    """Select projected centres already available from the rendered overlay."""
    ids=np.asarray(ids)
    xy=np.asarray(xy,dtype=float)
    points=np.asarray(polygon,dtype=float)
    width,height=viewport
    if not np.isfinite([width,height]).all() or min(width,height)<=0:
        raise ValueError("Lasso requires a finite, non-empty canvas projection.")
    if ids.ndim==1 and not len(ids) and not xy.size:
        xy=xy.reshape(0,2)
    if ids.ndim!=1 or xy.shape!=(len(ids),2):
        raise ValueError("Pass one particle ID per XY coordinate.")
    if points.size == 0:
        return ids[:0]
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Lasso polygon must contain finite XY screen points.")
    if len(points) < 3 or len(np.unique(points, axis=0)) < 3:
        return ids[:0]
    epsilon = 1e-7
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    if np.any(hi-lo <= epsilon):
        return ids[:0]
    vectors = points - points[0]
    farthest = vectors[np.argmax(np.einsum("ni,ni->n", vectors, vectors))]
    twice_area = farthest[0]*vectors[:, 1] - farthest[1]*vectors[:, 0]
    if np.all(np.abs(twice_area) <= epsilon*np.hypot(*farthest)):
        return ids[:0]

    ix=np.arange(len(ids))
    x,y=xy.T
    visible = ((x >= 0) & (x < width) & (y >= 0) & (y < height)
               & (x >= lo[0]-epsilon) & (x <= hi[0]+epsilon)
               & (y >= lo[1]-epsilon) & (y <= hi[1]+epsilon))
    ix, x, y = ix[visible], x[visible], y[visible]
    if not len(ix):
        return ids[:0]

    inside = np.zeros(len(ix), dtype=bool)
    edge = np.zeros_like(inside)
    # O(candidate count) scratch space independent of how many drag events
    # were recorded. Do not broadcast the vertices against the whole table.
    ax, ay = points[-1]
    for bx, by in points:
        dx, dy = bx - ax, by - ay
        length = np.hypot(dx, dy)
        if length > epsilon:
            on_span = ((x >= min(ax, bx)-epsilon) & (x <= max(ax, bx)+epsilon)
                       & (y >= min(ay, by)-epsilon) & (y <= max(ay, by)+epsilon))
            if np.any(on_span):
                ii = np.flatnonzero(on_span)
                distance_times_length = dx*(y[ii]-ay) - dy*(x[ii]-ax)
                edge[ii] |= np.abs(distance_times_length) <= epsilon*length
            if dy != 0:
                # A half-open crossing test counts adjacent edges' shared
                # vertices once, even when individual edges are horizontal.
                jj = np.flatnonzero((ay > y) != (by > y))
                inside[jj] ^= x[jj] < ax + ((y[jj]-ay) / dy) * dx
        ax, ay = bx, by
    return ids[ix[inside | edge]]

"""Surface geometry primitives for semilandmark sliding.

This module provides the geometric operations that surface semilandmarks
require in addition to the thin-plate-spline machinery of :mod:`._kernels`:

- tangent-plane basis estimation by local principal component analysis
  (from a sparse point cloud, or from a dense surface mesh), and
- reprojection of a slid point onto a triangular surface mesh via the
  closest point over candidate triangles.

The tangent-plane basis spans the two in-plane sliding directions of a
surface semilandmark; the surface normal (least-variance direction) is
returned as well for callers that need it.  See [Gunz_2005]_.

References
----------
.. [Gunz_2005] Gunz, P., Mitteroecker, P., Bookstein, F.L., 2005.
   Semilandmarks in Three Dimensions. In: Slice, D.E. (Ed.), Modern
   Morphometrics in Physical Anthropology. Developments in Primatology:
   Progress and Prospects. Springer, pp. 73-98.
"""

# Copyright 2026 Koji Noshita
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import numpy as np
import scipy as sp

# Default number of neighbors for the local-PCA tangent-plane estimate.
# Matches the common choice of self + 4 nearest neighbors used for sparse
# point-cloud tangent planes in geomorph.
_TANGENT_NEIGHBORS_POINTCLOUD = 5

# Default number of dense-mesh vertices used for the local-PCA tangent
# plane in the mesh-based path.  Denser than the point-cloud default
# because mesh vertices are far more numerous than semilandmarks.
_TANGENT_NEIGHBORS_MESH = 12

# Number of nearest mesh vertices whose incident triangles are considered
# as candidates when reprojecting a point onto the surface.
_REPROJECT_CANDIDATE_VERTICES = 8

# Degenerate-triangle tolerance for the barycentric denominator.
_DEGENERATE_TRIANGLE_TOL = 1e-30

# Connected vertices to gather (as a multiple of the neighbor count) before
# selecting the nearest for the local-PCA tangent estimate. The margin keeps the
# point's true local neighborhood within the connectivity-restricted patch.
_TANGENT_NEIGHBORHOOD_FACTOR = 4

# Safety cap on BFS rings for the adaptive closest-face reprojection.
_REPROJECT_MAX_RING = 64

# Consecutive no-improvement rings tolerated before the adaptive reprojection
# BFS stops (patience against a distance plateau on a non-convex surface).
_REPROJECT_PATIENCE = 2


def tangent_plane_basis(neighborhood):
    """Estimate a tangent-plane basis by local principal component analysis.

    The two directions of greatest variation of the neighborhood span the
    tangent plane; the direction of least variation is the surface normal.

    Parameters
    ----------
    neighborhood : ndarray, shape (n_points, n_dim)
        Local neighborhood point coordinates (including the query point).
        ``n_dim`` must be 3 for surface semilandmarks.

    Returns
    -------
    v : ndarray, shape (n_dim,)
        First tangent direction (largest-variance eigenvector, unit norm).
    w : ndarray, shape (n_dim,)
        Second tangent direction (second-largest-variance eigenvector).
    normal : ndarray, shape (n_dim,)
        Surface normal (least-variance eigenvector, unit norm).
    """
    neighborhood = np.asarray(neighborhood, dtype=np.float64)
    centered = neighborhood - neighborhood.mean(axis=0)
    # Right singular vectors of the centered neighborhood are the principal
    # axes, ordered by descending singular value.
    _, _, vt = np.linalg.svd(centered, full_matrices=True)
    v = vt[0]
    w = vt[1]
    normal = vt[-1]
    return v, w, normal


def surface_tangent_planes_pointcloud(X, surface_indices, n_neighbors=None):
    """Tangent-plane bases for surface semilandmarks from a sparse point cloud.

    For each surface semilandmark, the tangent plane is estimated from the
    ``n_neighbors`` nearest points in the configuration ``X`` (including the
    semilandmark itself).  This is the mesh-free fallback for when no
    external surface is available: the plane is inferred from the landmark
    cloud.

    Parameters
    ----------
    X : ndarray, shape (n_landmarks, n_dim)
        Full configuration (all landmarks and semilandmarks).
    surface_indices : ndarray, shape (n_surface,)
        Indices of the surface semilandmarks within ``X``.
    n_neighbors : int, optional
        Number of neighbors (including self) for the local PCA.
        Defaults to :data:`_TANGENT_NEIGHBORS_POINTCLOUD`, clipped to the
        number of available points.

    Returns
    -------
    planes : ndarray, shape (n_surface, 2, n_dim)
        ``planes[j, 0]`` and ``planes[j, 1]`` are the two tangent
        directions ``v`` and ``w`` for surface semilandmark ``j``.
    """
    X = np.asarray(X, dtype=np.float64)
    surface_indices = np.asarray(surface_indices, dtype=np.intp)
    n_landmarks, n_dim = X.shape

    if n_neighbors is None:
        n_neighbors = _TANGENT_NEIGHBORS_POINTCLOUD
    n_neighbors = int(min(n_neighbors, n_landmarks))

    tree = sp.spatial.cKDTree(X)
    planes = np.empty((len(surface_indices), 2, n_dim), dtype=np.float64)
    for j, s in enumerate(surface_indices):
        _, nbr_idx = tree.query(X[s], k=n_neighbors)
        nbr_idx = np.atleast_1d(nbr_idx)
        v, w, _ = tangent_plane_basis(X[nbr_idx])
        planes[j, 0] = v
        planes[j, 1] = w
    return planes


def surface_tangent_planes_mesh(
    query_points, mesh_vertices, n_neighbors=None, tree=None
):
    """Tangent-plane bases for surface semilandmarks from a dense mesh.

    For each query point, the tangent plane is estimated from the
    ``n_neighbors`` nearest vertices of the surface mesh.  Because the mesh
    is a dense sample of the measured surface, this is more faithful to the
    actual surface geometry than the point-cloud fallback.

    Parameters
    ----------
    query_points : ndarray, shape (n_query, n_dim)
        Current positions of the surface semilandmarks.
    mesh_vertices : ndarray, shape (n_vertices, n_dim)
        Surface mesh vertex coordinates (in the same frame as
        ``query_points``).
    n_neighbors : int, optional
        Number of mesh vertices for the local PCA.  Defaults to
        :data:`_TANGENT_NEIGHBORS_MESH`, clipped to the vertex count.
    tree : scipy.spatial.cKDTree, optional
        Precomputed KD-tree over ``mesh_vertices``.  Built if not provided.

    Returns
    -------
    planes : ndarray, shape (n_query, 2, n_dim)
        Two tangent directions ``v`` and ``w`` per query point.
    """
    query_points = np.asarray(query_points, dtype=np.float64)
    mesh_vertices = np.asarray(mesh_vertices, dtype=np.float64)
    n_query, n_dim = query_points.shape
    n_vertices = len(mesh_vertices)

    if n_neighbors is None:
        n_neighbors = _TANGENT_NEIGHBORS_MESH
    n_neighbors = int(min(n_neighbors, n_vertices))

    if tree is None:
        tree = sp.spatial.cKDTree(mesh_vertices)

    planes = np.empty((n_query, 2, n_dim), dtype=np.float64)
    for j in range(n_query):
        _, nbr_idx = tree.query(query_points[j], k=n_neighbors)
        nbr_idx = np.atleast_1d(nbr_idx)
        v, w, _ = tangent_plane_basis(mesh_vertices[nbr_idx])
        planes[j, 0] = v
        planes[j, 1] = w
    return planes


def build_vertex_faces(faces, n_vertices):
    """Build a vertex-to-incident-faces adjacency list.

    Parameters
    ----------
    faces : ndarray, shape (n_faces, 3)
        Triangle vertex indices.
    n_vertices : int
        Number of vertices in the mesh.

    Returns
    -------
    vertex_faces : list of ndarray
        ``vertex_faces[i]`` holds the indices of faces incident to vertex
        ``i``.
    """
    faces = np.asarray(faces, dtype=np.intp)
    buckets = [[] for _ in range(n_vertices)]
    for f_idx, (a, b, c) in enumerate(faces):
        buckets[a].append(f_idx)
        buckets[b].append(f_idx)
        buckets[c].append(f_idx)
    return [np.asarray(b, dtype=np.intp) for b in buckets]


def _closest_points_on_triangles(p, a, b, c):
    """Closest points from ``p`` to each triangle ``(a, b, c)``.

    Vectorized region test after Ericson, *Real-Time Collision Detection*
    (2005), Section 5.1.5.

    Parameters
    ----------
    p : ndarray, shape (n_dim,)
        Query point.
    a, b, c : ndarray, shape (n_tri, n_dim)
        Triangle vertices.

    Returns
    -------
    closest : ndarray, shape (n_tri, n_dim)
        Closest point on each triangle to ``p``.
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    denom = va + vb + vc
    safe = np.where(np.abs(denom) > _DEGENERATE_TRIANGLE_TOL, denom, 1.0)
    v_face = (vb / safe)[:, None]
    w_face = (vc / safe)[:, None]
    closest = a + ab * v_face + ac * w_face

    # Edge BC: b + t (c - b)
    bc_num = d4 - d3
    bc_den = (d4 - d3) + (d5 - d6)
    bc_safe = np.where(np.abs(bc_den) > _DEGENERATE_TRIANGLE_TOL, bc_den, 1.0)
    t_bc = np.clip(bc_num / bc_safe, 0.0, 1.0)[:, None]
    pt_bc = b + t_bc * (c - b)
    mask_bc = (va <= 0) & (bc_num >= 0) & ((d5 - d6) >= 0)
    closest = np.where(mask_bc[:, None], pt_bc, closest)

    # Edge AC: a + t ac
    ac_den = d2 - d6
    ac_safe = np.where(np.abs(ac_den) > _DEGENERATE_TRIANGLE_TOL, ac_den, 1.0)
    t_ac = np.clip(d2 / ac_safe, 0.0, 1.0)[:, None]
    pt_ac = a + t_ac * ac
    mask_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    closest = np.where(mask_ac[:, None], pt_ac, closest)

    # Edge AB: a + t ab
    ab_den = d1 - d3
    ab_safe = np.where(np.abs(ab_den) > _DEGENERATE_TRIANGLE_TOL, ab_den, 1.0)
    t_ab = np.clip(d1 / ab_safe, 0.0, 1.0)[:, None]
    pt_ab = a + t_ab * ab
    mask_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    closest = np.where(mask_ab[:, None], pt_ab, closest)

    # Vertex regions (applied last so they take precedence).
    mask_c = (d6 >= 0) & (d5 <= d6)
    closest = np.where(mask_c[:, None], c, closest)
    mask_b = (d3 >= 0) & (d4 <= d3)
    closest = np.where(mask_b[:, None], b, closest)
    mask_a = (d1 <= 0) & (d2 <= 0)
    closest = np.where(mask_a[:, None], a, closest)

    return closest


def closest_point_on_triangle(p, a, b, c):
    """Closest point on a single triangle to ``p``.

    Parameters
    ----------
    p : ndarray, shape (n_dim,)
        Query point.
    a, b, c : ndarray, shape (n_dim,)
        Triangle vertices.

    Returns
    -------
    closest : ndarray, shape (n_dim,)
        Closest point on triangle ``(a, b, c)`` to ``p``.
    """
    p = np.asarray(p, dtype=np.float64)
    tri = _closest_points_on_triangles(
        p,
        np.asarray(a, dtype=np.float64)[None, :],
        np.asarray(b, dtype=np.float64)[None, :],
        np.asarray(c, dtype=np.float64)[None, :],
    )
    return tri[0]


def nearest_points_on_mesh(
    query_points,
    vertices,
    faces,
    vertex_faces=None,
    tree=None,
    n_candidate_vertices=None,
):
    """Reproject points onto a triangular surface mesh.

    Each query point is replaced by its closest point on the mesh surface.
    Candidate triangles are those incident to the nearest mesh vertices,
    which prunes the search from all faces to a small local set.

    Parameters
    ----------
    query_points : ndarray, shape (n_query, n_dim)
        Points to reproject (in the same frame as ``vertices``).
    vertices : ndarray, shape (n_vertices, n_dim)
        Mesh vertex coordinates.
    faces : ndarray, shape (n_faces, 3)
        Triangle vertex indices.
    vertex_faces : list of ndarray, optional
        Precomputed vertex-to-face adjacency from :func:`build_vertex_faces`.
        Built if not provided.
    tree : scipy.spatial.cKDTree, optional
        Precomputed KD-tree over ``vertices``.  Built if not provided.
    n_candidate_vertices : int, optional
        Number of nearest vertices whose incident faces are searched.
        Defaults to :data:`_REPROJECT_CANDIDATE_VERTICES`.

    Returns
    -------
    projected : ndarray, shape (n_query, n_dim)
        Reprojected points on the mesh surface.
    """
    query_points = np.asarray(query_points, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.intp)
    n_vertices = len(vertices)

    if n_candidate_vertices is None:
        n_candidate_vertices = _REPROJECT_CANDIDATE_VERTICES
    n_candidate_vertices = int(min(n_candidate_vertices, n_vertices))

    if tree is None:
        tree = sp.spatial.cKDTree(vertices)
    if vertex_faces is None:
        vertex_faces = build_vertex_faces(faces, n_vertices)

    projected = np.empty_like(query_points)
    for j in range(len(query_points)):
        p = query_points[j]
        # Gather candidate faces incident to the nearest vertices, expanding
        # the window if the nearest vertices happen to be unreferenced
        # (isolated) so the candidate set is never empty for a mesh with faces.
        k = n_candidate_vertices
        cand_faces = np.empty(0, dtype=np.intp)
        while True:
            _, nbr_vertices = tree.query(p, k=k)
            nbr_vertices = np.atleast_1d(nbr_vertices)
            incident = [
                vertex_faces[vi] for vi in nbr_vertices if vertex_faces[vi].size
            ]
            if incident:
                cand_faces = np.unique(np.concatenate(incident))
                break
            if k >= n_vertices:
                break
            k = min(k * 2, n_vertices)
        if cand_faces.size == 0:
            # No incident faces anywhere near the point; leave it in place.
            projected[j] = p
            continue
        tri = faces[cand_faces]
        closest = _closest_points_on_triangles(
            p, vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
        )
        dist2 = np.einsum("ij,ij->i", closest - p, closest - p)
        projected[j] = closest[np.argmin(dist2)]
    return projected


def build_face_adjacency(faces):
    """Build a face-to-edge-neighbor-faces adjacency list.

    Two faces are neighbors when they share an edge.  Non-manifold edges
    (shared by more than two faces) link all their incident faces pairwise,
    which keeps the BFS connected even on an imperfect mesh.

    Parameters
    ----------
    faces : ndarray, shape (n_faces, 3)
        Triangle vertex indices.

    Returns
    -------
    face_adjacency : list of ndarray
        ``face_adjacency[f]`` holds the indices of faces sharing an edge with
        face ``f``.
    """
    faces = np.asarray(faces, dtype=np.intp)
    n_faces = len(faces)
    edge_map = {}
    for f_idx in range(n_faces):
        a, b, c = faces[f_idx]
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            edge_map.setdefault(key, []).append(f_idx)
    adjacency = [set() for _ in range(n_faces)]
    for incident_faces in edge_map.values():
        m = len(incident_faces)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                adjacency[incident_faces[i]].add(incident_faces[j])
                adjacency[incident_faces[j]].add(incident_faces[i])
    return [np.asarray(sorted(s), dtype=np.intp) for s in adjacency]


def bootstrap_seed_faces(
    query_points,
    vertices,
    faces,
    vertex_faces=None,
    tree=None,
    n_candidate_vertices=None,
):
    """Initial seed face per query point for the topological engine.

    Uses the nearest mesh vertices' incident faces to find each query point's
    closest face.  Called once, from the semilandmarks' initial on-surface
    positions (where the nearest vertex reliably lies on the correct local
    patch).  Later iterations track the seed by face adjacency, which keeps
    this one-time Euclidean query from reintroducing thin-sheet leakage.

    Returns
    -------
    seed_faces : ndarray, shape (n_query,)
        Index of the closest incident face per query point (0 if none found).
    """
    query_points = np.asarray(query_points, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.intp)
    n_vertices = len(vertices)

    if n_candidate_vertices is None:
        n_candidate_vertices = _REPROJECT_CANDIDATE_VERTICES
    n_candidate_vertices = int(min(n_candidate_vertices, n_vertices))
    if tree is None:
        tree = sp.spatial.cKDTree(vertices)
    if vertex_faces is None:
        vertex_faces = build_vertex_faces(faces, n_vertices)

    seeds = np.zeros(len(query_points), dtype=np.intp)
    for j in range(len(query_points)):
        p = query_points[j]
        k = n_candidate_vertices
        cand_faces = np.empty(0, dtype=np.intp)
        while True:
            _, nbr = tree.query(p, k=k)
            nbr = np.atleast_1d(nbr)
            incident = [vertex_faces[vi] for vi in nbr if vertex_faces[vi].size]
            if incident:
                cand_faces = np.unique(np.concatenate(incident))
                break
            if k >= n_vertices:
                break
            k = min(k * 2, n_vertices)
        if cand_faces.size == 0:
            continue
        tri = faces[cand_faces]
        closest = _closest_points_on_triangles(
            p, vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
        )
        d2 = np.einsum("ij,ij->i", closest - p, closest - p)
        seeds[j] = int(cand_faces[int(np.argmin(d2))])
    return seeds


def surface_tangent_planes_mesh_bfs(
    query_points,
    seed_faces,
    vertices,
    faces,
    face_adjacency,
    n_neighbors=None,
    min_neighborhood=None,
    max_ring=None,
):
    """Tangent-plane bases from a connectivity-restricted local PCA.

    For each query point, candidate mesh vertices are gathered by a
    face-adjacency BFS from the point's seed face (until at least
    ``min_neighborhood`` vertices are collected); the tangent plane is the
    local PCA of the ``n_neighbors`` of those nearest to the query point.

    Restricting the candidates to the connected patch keeps the estimate from
    mixing in vertices across a thin sheet or a disconnected surface (the
    Euclidean-nearest-vertex leakage of :func:`surface_tangent_planes_mesh`).
    Selecting the vertices nearest to the point keeps the estimate a
    continuous function of the point position, which the sliding iteration
    needs in order to converge.

    Parameters
    ----------
    query_points : ndarray, shape (n_query, n_dim)
        Current positions of the surface semilandmarks (n_dim == 3).
    seed_faces : ndarray, shape (n_query,)
        Face each query point currently sits on.
    vertices : ndarray, shape (n_vertices, n_dim)
        Mesh vertex coordinates.
    faces : ndarray, shape (n_faces, 3)
        Triangle vertex indices.
    face_adjacency : list of ndarray
        Face adjacency from :func:`build_face_adjacency`.
    n_neighbors : int, optional
        Vertices for the local PCA; defaults to
        :data:`_TANGENT_NEIGHBORS_MESH`.
    min_neighborhood : int, optional
        Minimum connected vertices to gather before selecting the nearest
        ``n_neighbors``; defaults to
        ``_TANGENT_NEIGHBORHOOD_FACTOR * n_neighbors``.
    max_ring : int, optional
        BFS ring cap; defaults to :data:`_REPROJECT_MAX_RING`.

    Returns
    -------
    planes : ndarray, shape (n_query, 2, 3)
        Two tangent directions per query point.
    """
    query_points = np.asarray(query_points, dtype=np.float64)
    seed_faces = np.asarray(seed_faces, dtype=np.intp)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.intp)

    if n_neighbors is None:
        n_neighbors = _TANGENT_NEIGHBORS_MESH
    if min_neighborhood is None:
        min_neighborhood = _TANGENT_NEIGHBORHOOD_FACTOR * n_neighbors
    if max_ring is None:
        max_ring = _REPROJECT_MAX_RING

    planes = np.empty((len(query_points), 2, 3), dtype=np.float64)
    for j in range(len(query_points)):
        p = query_points[j]
        seed = int(seed_faces[j])
        visited = {seed}
        frontier = [seed]
        vert_set = set(int(v) for v in faces[seed])
        ring = 0
        while len(vert_set) < min_neighborhood and frontier and ring < max_ring:
            nxt = []
            for f in frontier:
                for nb in face_adjacency[f]:
                    nb = int(nb)
                    if nb not in visited:
                        visited.add(nb)
                        nxt.append(nb)
                        vert_set.update(int(v) for v in faces[nb])
            frontier = nxt
            ring += 1
        verts = np.fromiter(vert_set, dtype=np.intp, count=len(vert_set))
        k = int(min(n_neighbors, len(verts)))
        d = np.linalg.norm(vertices[verts] - p, axis=1)
        nearest = verts[np.argsort(d)[:k]]
        v, w, _ = tangent_plane_basis(vertices[nearest])
        planes[j, 0] = v
        planes[j, 1] = w
    return planes


def nearest_points_on_mesh_bfs(
    query_points, vertices, faces, seed_faces, face_adjacency, max_ring=None
):
    """Reproject points onto the mesh via an adaptive face-adjacency BFS.

    From each point's seed face the search expands ring by ring, tracking the
    closest point found, and stops once rings stop improving it (the closest
    point is interior to the searched region, which certifies a local
    minimum), capped at ``max_ring``.  Because the search follows surface
    connectivity, it cannot jump to a nearby disconnected sheet.  It also never
    misses a large triangle whose vertices are not the query's nearest (the
    candidate-selection failure of the vertex-based search).

    Parameters
    ----------
    query_points : ndarray, shape (n_query, n_dim)
        Points to reproject.
    vertices : ndarray, shape (n_vertices, n_dim)
        Mesh vertex coordinates.
    faces : ndarray, shape (n_faces, 3)
        Triangle vertex indices.
    seed_faces : ndarray, shape (n_query,)
        Seed face per query point (its face from the previous iteration).
    face_adjacency : list of ndarray
        Face adjacency from :func:`build_face_adjacency`.
    max_ring : int, optional
        BFS ring cap; defaults to :data:`_REPROJECT_MAX_RING`.

    Returns
    -------
    projected : ndarray, shape (n_query, n_dim)
        Reprojected points.
    new_seed_faces : ndarray, shape (n_query,)
        The face each point landed on (the seed for the next iteration).
    """
    if max_ring is None:
        max_ring = _REPROJECT_MAX_RING
    query_points = np.asarray(query_points, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.intp)
    seed_faces = np.asarray(seed_faces, dtype=np.intp)

    projected = np.empty_like(query_points)
    new_seeds = np.empty(len(query_points), dtype=np.intp)
    for j in range(len(query_points)):
        p = query_points[j]
        seed = int(seed_faces[j])
        visited = {seed}
        frontier = [seed]
        best_dist = np.inf
        best_pt = p
        best_face = seed
        ring = 0
        no_improve = 0
        while frontier and ring <= max_ring:
            frontier_arr = np.asarray(frontier, dtype=np.intp)
            tri = faces[frontier_arr]
            closest = _closest_points_on_triangles(
                p, vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
            )
            d2 = np.einsum("ij,ij->i", closest - p, closest - p)
            k = int(np.argmin(d2))
            if d2[k] < best_dist:
                best_dist = float(d2[k])
                best_pt = closest[k]
                best_face = int(frontier_arr[k])
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= _REPROJECT_PATIENCE:
                    break
            nxt = []
            for f in frontier:
                for nb in face_adjacency[f]:
                    nb = int(nb)
                    if nb not in visited:
                        visited.add(nb)
                        nxt.append(nb)
            frontier = nxt
            ring += 1
        projected[j] = best_pt
        new_seeds[j] = best_face
    return projected, new_seeds

"""Tests for surface geometry primitives."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ktch.landmark._geometry import (
    bootstrap_seed_faces,
    build_face_adjacency,
    build_vertex_faces,
    closest_point_on_triangle,
    nearest_points_on_mesh,
    nearest_points_on_mesh_bfs,
    surface_tangent_planes_mesh,
    surface_tangent_planes_mesh_bfs,
    surface_tangent_planes_pointcloud,
    tangent_plane_basis,
)

###########################################################
#   tangent_plane_basis
###########################################################


def test_tangent_plane_basis_planar():
    """Points on the xy-plane give xy tangents and a z normal."""
    rng = np.random.default_rng(0)
    pts = np.column_stack(
        [rng.standard_normal(20), rng.standard_normal(20), np.zeros(20)]
    )
    v, w, normal = tangent_plane_basis(pts)

    # Normal is (near) the z-axis; tangents lie in the xy-plane.
    assert abs(normal[2]) == pytest.approx(1.0, abs=1e-8)
    assert abs(v[2]) == pytest.approx(0.0, abs=1e-8)
    assert abs(w[2]) == pytest.approx(0.0, abs=1e-8)
    # Basis is orthonormal.
    assert_allclose(np.linalg.norm(v), 1.0, atol=1e-10)
    assert_allclose(np.dot(v, w), 0.0, atol=1e-10)
    assert_allclose(np.dot(v, normal), 0.0, atol=1e-10)


def test_tangent_plane_basis_tilted():
    """Normal aligns with the true normal of a tilted plane."""
    rng = np.random.default_rng(1)
    # Plane spanned by e1 and (e2+e3)/sqrt(2); normal = (e2-e3)/sqrt(2).
    u1 = np.array([1.0, 0.0, 0.0])
    u2 = np.array([0.0, 1.0, 1.0]) / np.sqrt(2)
    coeffs = rng.standard_normal((30, 2))
    pts = coeffs @ np.vstack([u1, u2])
    _, _, normal = tangent_plane_basis(pts)
    expected = np.array([0.0, 1.0, -1.0]) / np.sqrt(2)
    assert abs(abs(np.dot(normal, expected)) - 1.0) < 1e-8


###########################################################
#   closest_point_on_triangle
###########################################################


@pytest.fixture
def unit_triangle():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    return a, b, c


def test_closest_point_interior(unit_triangle):
    a, b, c = unit_triangle
    p = np.array([0.25, 0.25, 1.0])
    assert_allclose(
        closest_point_on_triangle(p, a, b, c), [0.25, 0.25, 0.0], atol=1e-12
    )


def test_closest_point_vertex_a(unit_triangle):
    a, b, c = unit_triangle
    p = np.array([-1.0, -1.0, 0.5])
    assert_allclose(closest_point_on_triangle(p, a, b, c), a, atol=1e-12)


def test_closest_point_vertex_b(unit_triangle):
    a, b, c = unit_triangle
    p = np.array([2.0, -0.5, 0.0])
    assert_allclose(closest_point_on_triangle(p, a, b, c), b, atol=1e-12)


def test_closest_point_edge_ab(unit_triangle):
    a, b, c = unit_triangle
    p = np.array([0.5, -1.0, 0.0])
    assert_allclose(closest_point_on_triangle(p, a, b, c), [0.5, 0.0, 0.0], atol=1e-12)


###########################################################
#   mesh reprojection
###########################################################


@pytest.fixture
def square_mesh():
    """Unit square in the z=0 plane, two triangles."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return vertices, faces


def test_build_vertex_faces(square_mesh):
    vertices, faces = square_mesh
    vf = build_vertex_faces(faces, len(vertices))
    # Vertex 0 and vertex 2 are shared by both triangles.
    assert set(vf[0].tolist()) == {0, 1}
    assert set(vf[2].tolist()) == {0, 1}
    assert set(vf[1].tolist()) == {0}
    assert set(vf[3].tolist()) == {1}


def test_nearest_points_on_mesh_above(square_mesh):
    vertices, faces = square_mesh
    query = np.array([[0.5, 0.5, 1.0], [0.2, 0.3, -2.0]])
    proj = nearest_points_on_mesh(query, vertices, faces)
    assert_allclose(proj, [[0.5, 0.5, 0.0], [0.2, 0.3, 0.0]], atol=1e-12)


def test_nearest_points_on_mesh_outside(square_mesh):
    vertices, faces = square_mesh
    # Beyond the +x edge: projects onto the boundary edge x=1.
    query = np.array([[2.0, 0.5, 1.0]])
    proj = nearest_points_on_mesh(query, vertices, faces)
    assert_allclose(proj, [[1.0, 0.5, 0.0]], atol=1e-12)


def test_nearest_points_on_mesh_stays_on_surface(square_mesh):
    vertices, faces = square_mesh
    rng = np.random.default_rng(3)
    query = np.column_stack(
        [
            rng.uniform(0.0, 1.0, 25),
            rng.uniform(0.0, 1.0, 25),
            rng.uniform(-1.0, 1.0, 25),
        ]
    )
    proj = nearest_points_on_mesh(query, vertices, faces)
    # All reprojected points lie on the z=0 surface.
    assert_allclose(proj[:, 2], 0.0, atol=1e-12)


###########################################################
#   surface tangent planes
###########################################################


def test_surface_tangent_planes_pointcloud_planar():
    """Planar cloud gives tangent planes with no z-component."""
    rng = np.random.default_rng(4)
    X = np.column_stack(
        [
            rng.uniform(0, 5, 40),
            rng.uniform(0, 5, 40),
            np.zeros(40),
        ]
    )
    surface_indices = np.array([10, 20, 30])
    planes = surface_tangent_planes_pointcloud(X, surface_indices)
    assert planes.shape == (3, 2, 3)
    # v and w lie in the xy-plane.
    assert_allclose(planes[:, :, 2], 0.0, atol=1e-8)


def test_surface_tangent_planes_mesh_planar(square_mesh):
    vertices, _ = square_mesh
    # Denser planar mesh cloud.
    rng = np.random.default_rng(5)
    dense = np.column_stack(
        [
            rng.uniform(0, 1, 200),
            rng.uniform(0, 1, 200),
            np.zeros(200),
        ]
    )
    query = np.array([[0.5, 0.5, 0.0]])
    planes = surface_tangent_planes_mesh(query, dense, n_neighbors=20)
    assert planes.shape == (1, 2, 3)
    assert_allclose(planes[:, :, 2], 0.0, atol=1e-8)


def test_nearest_points_on_mesh_isolated_vertices():
    """Isolated (unreferenced) vertices near the query must not crash."""
    # One real triangle far away, plus isolated vertices clustered near origin.
    real = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [10.0, 0.0, 1.0]])
    isolated = np.array([[0.01 * i, 0.0, 0.0] for i in range(8)])
    vertices = np.vstack([real, isolated])
    faces = np.array([[0, 1, 2]])  # only the first 3 vertices are referenced
    query = np.array([[0.0, 0.0, 0.0]])

    proj = nearest_points_on_mesh(query, vertices, faces)
    # The only face is the real triangle; nearest point is its closest point.
    expected = closest_point_on_triangle(query[0], *vertices[faces[0]])
    assert_allclose(proj[0], expected, atol=1e-9)


###########################################################
#   topological engine: adjacency, seeds, BFS reprojection
###########################################################


def _grid_sheet(z=0.0, n=6, span=0.5, offset=0):
    """A flat triangulated grid sheet at height ``z``.

    Returns ``(vertices, faces)``; ``offset`` shifts the face indices so
    several sheets can be concatenated into one mesh.
    """
    xs = np.linspace(0.0, span, n)
    gx, gy = np.meshgrid(xs, xs)
    vertices = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = offset + i * n + j
            faces += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return vertices, np.asarray(faces, dtype=np.intp)


def _brute_closest(p, vertices, faces):
    """Closest point on the whole mesh by scanning every face."""
    best, best_d = None, np.inf
    for tri in faces:
        cp = closest_point_on_triangle(
            p, vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        )
        d = np.linalg.norm(cp - p)
        if d < best_d:
            best_d, best = d, cp
    return best


def test_build_face_adjacency_shares_edge():
    """Triangles sharing an edge are mutual neighbors; disjoint ones are not."""
    faces = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6]], dtype=np.intp)
    adj = build_face_adjacency(faces)
    assert 1 in adj[0] and 0 in adj[1]  # faces 0, 1 share edge (1, 2)
    assert 2 not in adj[0]  # face 2 is disjoint
    assert adj[2].size == 0


def test_bootstrap_seed_faces_on_surface():
    """A point on the surface seeds a face that actually contains it."""
    vertices, faces = _grid_sheet()
    vf = build_vertex_faces(faces, len(vertices))
    q = np.array([[0.22, 0.13, 0.0]])
    seeds = bootstrap_seed_faces(q, vertices, faces, vertex_faces=vf)
    tri = faces[seeds[0]]
    cp = closest_point_on_triangle(q[0], *vertices[tri])
    assert_allclose(cp, q[0], atol=1e-12)


def test_reproject_bfs_matches_bruteforce():
    """From a good seed, BFS reprojection equals a brute-force closest search."""
    vertices, faces = _grid_sheet(n=8)
    adj = build_face_adjacency(faces)
    vf = build_vertex_faces(faces, len(vertices))
    rng = np.random.default_rng(1)
    q = vertices[rng.integers(0, len(vertices), 30)] + rng.normal(
        scale=0.03, size=(30, 3)
    )
    seeds = bootstrap_seed_faces(q, vertices, faces, vertex_faces=vf)
    proj, _ = nearest_points_on_mesh_bfs(q, vertices, faces, seeds, adj)
    brute = np.array([_brute_closest(p, vertices, faces) for p in q])
    assert_allclose(proj, brute, atol=1e-10)


def test_reproject_bfs_fixes_candidate_selection():
    """BFS finds a large closest triangle the vertex-based search misses.

    Regression for the candidate-selection failure of
    :func:`nearest_points_on_mesh`: the true closest face is a big triangle
    whose vertices are not among the query's nearest.  The vertex-incident
    candidate set never contains it.
    """
    big = np.array([[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [0.0, 5.0, 0.0]])
    # Small triangles at z=1 have vertices ~1 unit from the query (closer
    # than the big triangle's far corners). They dominate the nearest-vertex
    # query while their surface is ~1 unit away.
    small_v, small_f = [], []
    for k, (dx, dy) in enumerate(
        [(0.4, 0), (0, 0.4), (-0.4, 0), (0, -0.4), (0.4, 0.4), (-0.4, -0.4)]
    ):
        o = 3 + 3 * k
        small_v += [[dx, dy, 1.0], [dx + 0.1, dy, 1.0], [dx, dy + 0.1, 1.0]]
        small_f.append([o, o + 1, o + 2])
    vertices = np.vstack([big, np.asarray(small_v)])
    faces = np.asarray([[0, 1, 2]] + small_f, dtype=np.intp)
    adj = build_face_adjacency(faces)
    vf = build_vertex_faces(faces, len(vertices))
    p = np.array([[0.0, 0.0, 0.1]])  # true closest is (0,0,0) on the big triangle

    old = nearest_points_on_mesh(p, vertices, faces, vertex_faces=vf)
    bfs, _ = nearest_points_on_mesh_bfs(p, vertices, faces, np.array([0]), adj)

    assert np.linalg.norm(old[0] - p[0]) > 0.5  # vertex search misses it
    assert_allclose(bfs[0], [0.0, 0.0, 0.0], atol=1e-9)  # BFS finds it


def test_reproject_bfs_stays_on_connected_sheet():
    """BFS reprojection does not jump to a close but disconnected sheet."""
    a_v, a_f = _grid_sheet(z=0.0)
    b_v, b_f = _grid_sheet(z=0.05, offset=len(a_v))
    vertices = np.vstack([a_v, b_v])
    faces = np.vstack([a_f, b_f])
    adj = build_face_adjacency(faces)
    vf = build_vertex_faces(faces, len(vertices))
    # Point between the sheets, globally closer to B (0.02) than A (0.03).
    p = np.array([[0.22, 0.13, 0.03]])
    seed_a = bootstrap_seed_faces(
        np.array([[0.22, 0.13, 0.0]]), vertices, faces, vertex_faces=vf
    )
    old = nearest_points_on_mesh(p, vertices, faces, vertex_faces=vf)
    bfs, _ = nearest_points_on_mesh_bfs(p, vertices, faces, seed_a, adj)
    assert old[0, 2] == pytest.approx(0.05, abs=1e-6)  # jumps to sheet B
    assert bfs[0, 2] == pytest.approx(0.0, abs=1e-6)  # stays on sheet A


def test_tangent_bfs_orthonormal_and_planar():
    """Connected-PCA tangent is orthonormal and correct on a flat sheet."""
    vertices, faces = _grid_sheet(n=8)
    adj = build_face_adjacency(faces)
    vf = build_vertex_faces(faces, len(vertices))
    q = np.array([[0.2, 0.24, 0.0]])
    seed = bootstrap_seed_faces(q, vertices, faces, vertex_faces=vf)
    planes = surface_tangent_planes_mesh_bfs(q, seed, vertices, faces, adj)
    v, w = planes[0]
    normal = np.cross(v, w)
    assert_allclose(np.linalg.norm(v), 1.0, atol=1e-10)
    assert_allclose(np.dot(v, w), 0.0, atol=1e-10)
    assert abs(normal[2]) == pytest.approx(1.0, abs=1e-8)  # flat sheet -> z normal


def test_tangent_bfs_ignores_disconnected_neighbors():
    """Connected tangent ignores a close disconnected cloud that corrupts the
    plain Euclidean nearest-vertex estimate.
    """
    a_v, a_f = _grid_sheet(z=0.0)
    adj = build_face_adjacency(a_f)
    vf = build_vertex_faces(a_f, len(a_v))
    q = np.array([[0.2, 0.2, 0.0]])
    seed = bootstrap_seed_faces(q, a_v, a_f, vertex_faces=vf)
    tan_alone = surface_tangent_planes_mesh_bfs(q, seed, a_v, a_f, adj)

    # An out-of-plane disconnected cloud next to q (isolated vertices, no faces).
    rng = np.random.default_rng(0)
    cloud = np.array([0.2, 0.2, 0.0]) + rng.uniform(-0.04, 0.04, size=(20, 3))
    vertices = np.vstack([a_v, cloud])
    tan_conn = surface_tangent_planes_mesh_bfs(q, seed, vertices, a_f, adj)
    tan_global = surface_tangent_planes_mesh(q, vertices, n_neighbors=12)

    # The connected estimate is unchanged by the cloud; the global one is not.
    assert_allclose(tan_conn, tan_alone, atol=1e-12)
    assert abs(np.cross(*tan_global[0])[2]) < 0.5  # global normal knocked off z

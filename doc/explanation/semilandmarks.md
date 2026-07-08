(semilandmarks)=

# Semilandmarks

Semilandmarks are points placed along curves or surfaces where discrete anatomical landmarks cannot be defined.
Unlike fixed landmarks, semilandmarks are allowed to slide along the structure during Procrustes superimposition to minimize bending energy or Procrustes distance.

## Why Semilandmarks?

Landmark-based morphometrics requires discrete, biologically/geometrically homologous points.
However, many biological structures have smooth curves or surfaces without clear anatomical features:

- Leaf edges
- Shell apertures
- Cranial vaults
- Tooth crowns

Semilandmarks extend landmark methods to capture shape information from these structures.

## Types of Semilandmarks

### Curve Semilandmarks

Points placed along a 2D or 3D curve.
Each point is constrained to slide along the tangent direction of the curve.

### Surface Semilandmarks

Points placed on a 3D surface (`n_dim=3`).
Each point is constrained to slide within the tangent plane of the surface at that point (two degrees of freedom), rather than along a single tangent direction as for curves.

Surface semilandmarks are specified by the `surfaces` parameter of {class}`~ktch.landmark.GeneralizedProcrustesAnalysis` as a 1-D array of the point indices allowed to slide on the surface.
Curve and surface semilandmarks can be combined in a single analysis; their index sets must be disjoint.

The tangent plane at each surface semilandmark is estimated by local principal component analysis, from one of two sources:

- Mesh-based (faithful to Gunz et al., 2005): a per-specimen triangular surface mesh is supplied via the `meshes` argument of `fit` / `fit_transform` as a list of `(vertices, faces)` pairs, one per specimen.
  The tangent plane is estimated from the surrounding mesh vertices, and each slid point is reprojected onto the mesh surface after sliding (the closest point on the triangular mesh).
  This keeps surface semilandmarks on the measured surface.
- Mesh-free fallback: when no mesh is supplied, the tangent plane is estimated from the nearest points of the landmark configuration itself, and no reprojection is performed.
  This is a degraded approximation for use when only coordinates are available; for strongly curved surfaces the points may drift slightly off the surface.

The source used during fitting is recorded in the fitted attribute `surface_tangent_source_` (`"mesh"` or `"pointcloud"`).

## The Sliding Algorithm

During Generalized Procrustes Analysis, semilandmarks are iteratively repositioned to minimize a criterion:

1. Bending energy minimization: Minimizes the thin-plate spline bending energy between each specimen and the reference (Bookstein, 1997).
2. Procrustes distance minimization: Minimizes the Procrustes distance to the reference.

### GPA Iteration with Semilandmarks

The full GPA loop with semilandmark sliding proceeds as follows (Gunz et al., 2005):

1. Center and scale all configurations
2. Compute the mean shape as a reference
3. Align each configuration to the reference via Procrustes superimposition
4. Slide semilandmarks (curve points along their tangent line, surface points within their tangent plane)
5. Re-project the slid semilandmarks back onto their constraint geometry (curves onto the original curve, surface points onto the mesh when supplied)
6. Re-center and re-scale
7. Update the mean shape
8. Repeat steps 3--7 until convergence

Steps 4--5 are the key additions for semilandmark analysis.
Curve and surface semilandmarks are combined into a single constraint system and slid together at each iteration (Gunz et al., 2005): each curve semilandmark contributes one tangent direction, and each surface semilandmark contributes the two directions spanning its tangent plane.
The bending energy matrix is built once per iteration from the current mean shape and shared across all specimens.

## Re-projection onto curves

After sliding, each semilandmark may drift off its original curve because the tangent direction is only a local linear approximation.
To maintain geometric consistency, slid points are re-projected onto their original curve (Gunz et al., 2005).

Gunz et al. (2005) describe this step as: "Replace each slid semilandmark by its nearest point on the (curving) surface."
In ktch, the original curve is approximated by piecewise-linear segments connecting the original (unslid) landmark positions, and this approximation is stored at the start of GPA and maintained throughout the iterative process.

### Original curve geometry

At the beginning of GPA, the original curve geometry is stored for each specimen.
During GPA iterations, this stored geometry undergoes the same similarity transformations (centering, scaling, rotation) as the sliding configurations, but is never modified by the sliding step itself. This ensures a stable projection target throughout the iterative process.

## Re-projection onto surfaces

For surface semilandmarks, the constraint manifold is the specimen mesh rather than a curve.
When a mesh is supplied, each slid surface semilandmark is replaced by its closest point on the triangular mesh after sliding, keeping it on the measured surface.
The mesh vertices undergo the same similarity transformations as the landmark configuration at each iteration, which keeps the surface aligned with the sliding points.
The mesh faces (topology) are constant.
Without a mesh, no surface re-projection is performed (the mesh-free fallback), and the tangent plane is re-estimated from the landmark cloud each iteration.
The dimension of the re-projection target matches the degrees of freedom of the semilandmark: a one-dimensional curve for curve semilandmarks, a two-dimensional surface for surface semilandmarks.

## Combining Landmarks and Semilandmarks

A typical configuration includes:

- Fixed landmarks: Anatomically defined points that do not slide
- Curve semilandmarks: Points along outline curves
- Surface semilandmarks: Points on 3D surfaces (if applicable)

All points are analyzed together in GPA, but only semilandmarks are allowed to slide.
The topology of each curve is specified as a matrix of `[before, slider, after]` index triplets,
where the first and last points of an open curve serve as fixed anchors.

## TPS Bending Energy

The thin-plate spline (TPS) bending energy measures the amount of non-affine deformation between two configurations.
Minimizing this quantity during sliding produces semilandmark positions that require the least local deformation to match the reference.

### TPS Kernel

The TPS kernel function depends on the dimensionality:

2D (biharmonic):

$$
U(r) = r^2 \log r
$$

3D (triharmonic):

$$
U(r) = -|r|
$$

where $r$ is the Euclidean distance between two points. ktch automatically selects the appropriate kernel based on the `n_dim` parameter.

### Closed-form Sliding Solution

For bending energy minimization, the optimal sliding displacements are computed using the closed-form weighted least squares solution (Bookstein 1997):

$$
T = -(U^\top L_k^{-1} U)^{-1} U^\top L_k^{-1} Y^0
$$

where $L_k^{-1}$ is the bending energy matrix (upper-left $k \times k$ block of the TPS system matrix inverse), $U$ encodes the tangent sliding directions, and $Y^0$ are the initial landmark positions.
For a combined analysis, $U$ has one column per curve semilandmark (its tangent direction) and two columns per surface semilandmark (the two directions spanning its tangent plane).
All semilandmarks are solved together in this single system.

## Considerations

### Advantages

- Captures shape information from smooth structures
- Compatible with standard GPA workflow
- Enables analysis of structures lacking discrete landmarks
- Works in both 2D and 3D

### Limitations

- Placement is somewhat arbitrary (no biological homology)
- Results can depend on sliding criterion choice
- Requires careful initialization of point positions
- The mesh-free surface fallback may not remain on the measured surface and converges to a looser tolerance; supply per-specimen meshes for surface-faithful results
- Placement of surface semilandmarks onto specimens (establishing correspondence from a template) is a separate step and is not provided by GPA

## References

- Bookstein, F.L., 1997. Landmark methods for forms without landmarks: morphometrics of group differences in outline shape. Medical image analysis 1, 225--243. [https://doi.org/10.1016/s1361-8415(97)85012-8](https://doi.org/10.1016/s1361-8415(97)85012-8)
- Gunz, P., Mitteroecker, P., Bookstein, F.L., 2005. Semilandmarks in three dimensions. In: Slice, D.E. (Ed.), Modern Morphometrics in Physical Anthropology. Kluwer Academic/Plenum Publishers, New York, pp. 73--98. [https://doi.org/10.1007/0-387-27614-9_3](https://doi.org/10.1007/0-387-27614-9_3)
- Gunz, P., Mitteroecker, P., 2013. Semilandmarks: a method for quantifying curves and surfaces. Hystrix, the Italian Journal of Mammalogy 24, 103--109. [https://doi.org/10.4404/hystrix-24.1-6292](https://doi.org/10.4404/hystrix-24.1-6292)

```{seealso}
- {doc}`landmark` for standard landmark-based methods
- {doc}`../tutorials/landmark/generalized_Procrustes_analysis` for GPA tutorial
- {doc}`../tutorials/landmark/gpa_with_semilandmarks` for semilandmark analysis tutorial
```

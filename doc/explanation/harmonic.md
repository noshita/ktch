(harmonic)=

# Harmonic-based Morphometrics

Harmonic-based morphometrics describes shape using mathematical functions that decompose outlines or surfaces into frequency components.
Unlike landmark methods, harmonic approaches do not require explicit point-to-point correspondence between specimens, though specimens should represent homologous structures.

## Elliptic Fourier Analysis (EFA)

Elliptic Fourier Analysis represents closed 2D outlines as a linear combination of sine and cosine functions at various frequencies.

### Mathematical Foundation

A closed 2D outline can be parameterized by arc length $t$ as:

$$
x(t) = A_0 + \sum_{n=1}^{N} \left( a_n \cos\frac{2\pi nt}{T} + b_n \sin\frac{2\pi nt}{T} \right)
$$

$$
y(t) = C_0 + \sum_{n=1}^{N} \left( c_n \cos\frac{2\pi nt}{T} + d_n \sin\frac{2\pi nt}{T} \right)
$$

where:

- $T$ is the total perimeter
- $N$ is the number of harmonics
- $a_n, b_n, c_n, d_n$ are Fourier coefficients

Each harmonic $n$ contributes four coefficients that together define an ellipse.
The first harmonic ($n=1$) captures the overall elliptical shape, while higher harmonics capture finer details.

### Normalization

Raw EFA coefficients contain information about position, size, rotation, and starting point.
For shape analysis, coefficients are typically normalized to remove these effects:

- Position normalization: Set the offsets ($A_0$, $C_0$) to 0
- Size normalization: Scale so the first harmonic has unit semi-major axis
- Rotation normalization: Rotate so the first harmonic is aligned with a reference axis
- Starting point normalization: Adjust phase to a standard starting point

In ktch, registration handles normalization automatically (`registration="first_order"`, the default; see {ref}`harmonic-registration` below):

```python
from ktch.harmonic import EllipticFourierAnalysis

efa = EllipticFourierAnalysis(n_harmonics=20)
coefficients = efa.fit_transform(outlines)
```

### Choosing the Number of Harmonics

The number of harmonics determines the level of detail captured:

| Harmonics | Detail Level | Use Case |
|-----------|--------------|----------|
| 1-5 | Coarse | Overall shape, major features |
| 10-20 | Moderate | Most biological applications |
| 30+ | Fine | Complex outlines, high resolution |

#### Practical guidelines

- Start with 20 harmonics for most biological shapes
- Examine reconstructed outlines to assess fit
- More harmonics = more coefficients = higher dimensionality
- Diminishing returns for very high harmonics

### Cumulative Fourier Power

The cumulative Fourier power indicates how much shape variance is captured by the first $n$ harmonics.
When the cumulative power exceeds 0.99, the harmonics capture 99% of the shape information.

### EFA for 3D Curves

ktch extends EFA to 3D closed curves by adding a third coordinate function $z(t)$.
This yields six coefficients per harmonic instead of four.

```python
# 3D outline analysis
efa_3d = EllipticFourierAnalysis(n_harmonics=20, n_dim=3)
coefficients_3d = efa_3d.fit_transform(outlines_3d)
```

3D normalization follows the algorithm described in Godefroy et al. (2012), removing size, orientation, and starting point variation from the first-harmonic ellipse.
As in 2D, it also sets the offsets to 0.
By default the running direction of each curve is kept, and it decides which side of the curve's plane faces +z (see {ref}`harmonic-registration`).
Godefroy et al. also correct the running direction by the sign of the y-sine component of the registered first harmonic.
With the frame's second axis taken from the minor-axis vector, that sign is never negative, and ktch does not apply the correction.
Earlier versions of ktch did, and it never changed a correctly built frame.

### General Codomain Dimension

The same expansion applies to data of any codomain dimension $D$ with `invariant_to=()`, which removes nothing.
Here `t` plays the role of the parameterization, analogous to `r_theta` in DHA and `theta_phi` in SPHARM.
For $D \in \{2, 3\}$ (spatial shape coordinates) `t` defaults to automatic arc-length parameterization.
For $D=1$ or $D>3$ the codomain holds non-shape data, `t` is required and should be derived from the corresponding shape, onto which the data is then mapped (`parameterization="precomputed"` states it).

## Spherical Harmonic Analysis

For 3D closed surfaces, spherical harmonics provide an analogous decomposition.
A closed surface can be represented using spherical harmonic basis functions $Y_l^m$, where $l$ is the degree (analogous to harmonic number) and $m$ is the order.

### Usage in ktch

ktch provides `SphericalHarmonicAnalysis` for working with spherical harmonic coefficients.
Note that coefficient estimation requires pre-estimated surface parameterization; direct estimation from surface coordinates alone is not currently supported.

```python
from ktch.harmonic import SphericalHarmonicAnalysis

sha = SphericalHarmonicAnalysis(n_harmonics=15)
coefficients = sha.fit_transform(parameterized_surfaces)
```

The codomain dimension is set by `n_dim` (default 3): use `n_dim=1` for a scalar field on the sphere, or any $D$ for an $\mathbb{R}^D$-valued field.

### Registration of SPHARM coefficients

SPHARM coefficients include position, orientation, and size, which will be removed for shape comparison.
{ref}`harmonic-registration` below applies to every method; this section adds what is particular to SPHARM.
`SphericalHarmonicAnalysis` removes them through its `registration` parameter (e.g., `"first_order"` uses the degree-1 ellipsoid to canonicalize orientation, the parameter sphere, and scale).
The same registration is available as a standalone transformer, `SphericalHarmonicRegistration`, for coefficients computed elsewhere (for example, SPHARM-PDM `.coef` files read with `read_spharmpdm_coef`):

```python
from ktch.harmonic import SphericalHarmonicRegistration

reg = SphericalHarmonicRegistration(method="first_order", scale=False)
registered = reg.fit_transform(coefficients)
```

It maps coefficients to coefficients and composes in a scikit-learn `Pipeline` before PCA on a morphospace.

#### What degree 1 leaves undetermined

The degree-1 ellipsoid fixes the principal axes only as lines: a half turn about any of its axes maps it onto itself.
What remains is a sign on each axis of the parameter sphere, eight patterns that describe the same surface with different correspondences between parameter values and surface points.
`first_order` chooses among the four that keep the handedness with `sign_method`: by default (`"parameter"`) the one that turns the parameter sphere least, and with `"shape"` the one that makes the surface's skewness positive, which depends on neither the parameterization nor the pose.
SPHARM-PDM has no intrinsic rule: the signs come from its eigensolver, a right-handedness constraint, and optionally a template or an explicit flip index.
On SPHARM-PDM's output the default keeps the pattern SPHARM-PDM settled on, up to the half turn about z described below; per-degree amplitude spectra agree under any pattern.
SPHARM-PDM's flip indices are the eight patterns (x is the longest axis in both programs):

| flip index | signs on (x, y, z) | proper rotation |
|---|---|---|
| 0 | (+, +, +) | yes |
| 1 | (+, -, -) | yes |
| 2 | (-, +, -) | yes |
| 3 | (-, -, +) | yes |
| 4 | (+, -, +) | no |
| 5 | (+, +, -) | no |
| 6 | (-, -, -) | no |
| 7 | (-, +, +) | no |

An odd number of minus signs reverses the handedness of the parameter sphere.
That is a reparameterization, not a mirror image of the shape, and unrelated to the `reflect` parameter.

To keep a frame the input already carries, register with `align_parameter=False`: the coordinates are rotated onto the parameter axes and the parameter sphere is left as it is.
This presupposes an upstream parameter alignment, which `canonical_form_report` checks on the output (`"canonical"` when the input was aligned, `"coupled"` when it was not).
SPHARM-PDM's frame differs from ktch's by a half turn about z for every specimen, a sign convention of its basis functions; a rotation shared by all specimens leaves a shape analysis unchanged.
See {doc}`../how-to/data/load_spharm`.

#### Correcting a specimen after registration

A specimen that registration placed on the wrong sign pattern looks rotated by a half turn about a principal axis, which is indistinguishable by eye from a specimen that is merely posed differently.
The two need different corrections.
A representative mismatch is a coupled discrepancy, in the coordinates and on the parameter sphere together; rotating the coordinates alone aligns the pose and leaves the correspondence broken, which no rendering shows and every coefficient-space comparison detects.
`rotate_spharm_coeffs` therefore takes the domain explicitly.
Use `domain="coupled"` to correct one specimen.
Use `domain="codomain"` or `domain="parameter"` for a convention applied to every specimen alike, such as a display up-axis or a pole placed at an anatomical landmark; applied uniformly, each leaves coefficient-space distances unchanged.
Per specimen, a single domain is sound only when the other half is supplied elsewhere: a field defined on the same parameter sphere receives the geometry's correction with `domain="parameter"`, and a codomain-only rotation of one specimen is safe only when its parameterization already carries the correspondence.
Do not register again after a correction; registration recomputes the frame and discards it.
`rotate_spharm_coeffs` warns when per-specimen rotations in one domain would send specimens that share the `first_order` frame to different frames.

### Applications

Spherical harmonic analysis is used for:

- Fruit shape analysis
- Grain morphology
- Organ shape quantification

## Disk Harmonic Analysis

For surfaces or scalar fields parameterized on a unit disk, disk harmonics provide a decomposition using Fourier–Bessel basis functions.
`DiskHarmonicAnalysis` expands an $\mathbb{R}^D$-valued function on the disk, with `n_dim` setting the codomain dimension (`n_dim=1` for a scalar field, `2`/`3` for planar/surface mappings).
It requires a pre-estimated disk parameterization $(r, \theta)$.

```python
from ktch.harmonic import DiskHarmonicAnalysis

dha = DiskHarmonicAnalysis(n_harmonics=10, n_dim=3)
coefficients = dha.fit_transform(surfaces, r_theta=r_theta)
```

(harmonic-registration)=

## Registration

### Shape, pose, and parameterization

Harmonic coefficients describe a specimen together with two things that are not its shape: its pose (position, orientation, size) and its parameterization (where a curve starts and which way it runs, or how a disk or a sphere is laid onto a surface).
For a 2D outline, write the coefficients of harmonic $n$ as a matrix that maps the unit circle onto the $n$-th ellipse:

$$
\begin{pmatrix} x_n \\ y_n \end{pmatrix} = C_n \begin{pmatrix} \cos n\theta \\ \sin n\theta \end{pmatrix},
\qquad
C_n = \begin{pmatrix} a_n & b_n \\ c_n & d_n \end{pmatrix},
\qquad
\theta = \frac{2\pi t}{T}.
$$

A rotation $R$ and a change of size $s$ act on every harmonic alike, $C_n \to s R C_n$, and a translation changes only the offsets $A_0$ and $C_0$.
Moving the start point by $\varphi$ rotates the parameter of harmonic $n$ by $n\varphi$, $C_n \to C_n P(n\varphi)$ with $P(\alpha)$ the rotation by $\alpha$.
Reversing the direction, $\theta \to -\theta$, negates the sine coefficients, $C_n \to C_n \operatorname{diag}(1, -1)$.
All of these describe the same shape.
Registration picks one representative of each such family, a canonical form, and distances between registered coefficients then compare shapes rather than poses or parameterizations.
The same holds for 3D curves, where $C_n$ is $3 \times 2$, for disk harmonics, whose parameter disk can be rotated or reflected, and for spherical harmonics, where a rotation of the parameter sphere mixes the coefficients within each degree.

### What registration removes

The groups of transformations that registration can remove are named after what they do to the specimen.
`"translation"`, `"rotation"` and `"scale"` move it in space, and `"reflection"` mirrors it.
`"parameter_rotation"` and `"parameter_reflection"` change its parameterization and leave it in place.
The first moves the start point of a curve or turns the parameter disk or sphere, and the second traces a curve the other way or reflects the disk or the sphere.
A group is removed when moving the input by any of its elements leaves the output unchanged.

The groups that move the specimen combine into the levels that statistical shape analysis names (Dryden and Mardia 2016):

| `invariant_to` | removed | level |
|---|---|---|
| `()` | nothing | configuration |
| `("translation",)` | position | centred configuration |
| `("translation", "scale")` | position and size | pre-shape |
| `("translation", "rotation")` | position and orientation | size-and-shape |
| `("translation", "rotation", "scale")` | position, orientation and size | shape |

Rotation and size are taken about a point that moves with the specimen, the centroid given by the constant term, and removing position moves that point to the origin.
Removing orientation or size while keeping position is not implemented, and `"reflection"`, which would give the reflection shape, is reserved.
The parameter groups add to these levels where the parameter domain allows it.

The first three levels need no registration method, since centring and dividing by a size are unique.
A pre-shape keeps the orientation: rotating the input rotates the output.
Removing rotation or a parameter group needs a method, which `registration` chooses.
A group left out of `invariant_to` changes the output by a fixed rule, or moves it among the finite set of candidates that the first order leaves open (see below).
For example, leaving `"parameter_reflection"` out keeps the direction of each 2D outline, and the same outline traced the other way gives coefficients whose sines are negated.

The default, `invariant_to="auto"`, lets the other arguments decide, as before `invariant_to` existed.
It treats 2D and 3D data as spatial coordinates and registers them by the first order, which SPHARM has for 3D data only.
With the defaults, this removes position, orientation and size, and in 2D also the direction.
For other data, such as colour values along an outline, set `invariant_to` and `parameterization` explicitly.

Invariance holds for the map from the parameterized input to its coefficients.
It is invariance of the shape only where the parameterization is unique up to the rotations and reflections of its domain.
Arc length is, while the area-preserving parameterization of SPHARM leaves more freedom than any registration of coefficients removes.

`scale_method` names the size that is divided out: the semi-major axis or the area of the first-order ellipse, the volume of the first-order ellipsoid, or the centroid size, the norm of the non-constant coefficients.
Each measure works with each method, and without one.

### First-order registration

The first harmonic $C_1$ maps the unit circle onto an ellipse, and its singular value decomposition $C_1 = U \Sigma V^\top$ reads the ellipse directly.
$U$ holds the directions of the ellipse's axes, $\Sigma$ their half-lengths, and $V$ the parameter values at which the curve passes the ends of the axes.
Rotating the specimen by $U^\top$ and moving the start point by $V$ turns $C_1$ into $\Sigma$: the major axis lies along $x$, and the curve starts at the end of the major axis.
Dividing by the semi-major axis, or by the square root of the ellipse's area, removes size.
This is the normalization of Kuhl and Giardina (1982) in 2D and of Godefroy et al. (2012) in 3D.
Disk harmonics read the first-order modes of the disk the same way, and spherical harmonics the degree-1 block, whose image of the unit sphere is the first-order ellipsoid.

A variant keeps the parameterization and rotates only the specimen, by the rotation nearest $C_1$ (the orthogonal factor of its polar decomposition).
It suits inputs whose parameterizations already correspond across specimens, such as the output of SPHARM-PDM.
Moment registration does not use the first order at all: it rotates the specimen onto the principal axes of the second moments of its coefficients and leaves the parameterization as it is.

In ktch, `registration="first_order"` (the default) performs first-order registration, `align_parameter=False` the variant, and `registration="moment"` moment registration.
`SphericalHarmonicRegistration` applies them to coefficients computed elsewhere.

### What the first order leaves open

The singular vectors fix the axes of the ellipse only as lines.
Changing the signs of matching columns, $U \to UD$ and $V \to VD$ with $D$ diagonal with entries $\pm 1$, leaves $C_1 = U \Sigma V^\top$ unchanged.
Each admissible $D$ gives another registration with the same first harmonic; together they form the residual group.
For a 2D outline, $D = -I$ turns the specimen by a half turn and moves the start point by half a period.
Harmonic $n$ then changes by the factor $(-1)^{n+1}$: the odd harmonics stay, and the even ones change sign.
For a 3D curve, the half turn about the normal of the first ellipse keeps the running direction, and two more elements turn the curve over and reverse its direction.
For spherical harmonics, the four sign patterns with determinant $+1$ act on the specimen and the parameter sphere together.
Moment registration leaves the signs of the principal axes open in the same way, on the specimen only.

### Choosing among the candidates

The first order cannot decide among these candidates, and the choice needs information from elsewhere.
Three sources are available:

- The parameterization: the candidate that moves the start point, the disk, or the parameter sphere least.
  It is right when the input's parameterizations correspond across specimens, as homologous start points do.
- The pose: the candidate nearest the orientation in which the specimen was digitized.
- The shape itself: an odd moment changes sign when its axis is reversed, and the candidate that makes the skewness along the registered axes positive depends on neither the parameterization nor the pose.

A shape that a candidate maps onto itself, such as a centrally symmetric outline under the half turn, has every odd moment zero along the axes that candidate reverses.
No statistic of the shape decides there: the candidates are the same shape with different correspondences.

The choice matters for every later comparison.
Specimens registered on different candidates have their coefficients changed by different elements of the residual group, and in coefficient space they separate by the candidate they were registered on rather than by their shape.
Near a tie of the quantity that decides, a small change of the specimen, such as noise in digitization, can move it to another candidate.

In ktch, `sign_method` selects the source: `"parameter"` (the default for first-order registration), `"codomain"` for the pose, and `"shape"` (the default for moment registration).
What a source leaves tied falls back to the pose, `flip` applies a candidate the user chooses, and `transform` issues a `SignAmbiguityWarning` when a choice was a tie or within the numerical precision of its statistics.

### Running direction and the side of a shape

The direction in which a curve is traced, and the orientation of a disk parameterization, belong to the parameterization, and they decide which side of the shape faces the viewer.
In 2D the plane gives a reference.
An outline traced clockwise has $\det C_1 < 0$, and no rotation of the specimen or shift of its start point turns its first harmonic into $\Sigma$: they reach $\operatorname{diag}(\sigma_1, -\sigma_2)$ at best.
Reversing the direction, $\theta \to -\theta$, makes the outline counterclockwise, and the same outline traced either way then gives the same coefficients.
Mirror images, such as left and right organs, cannot be brought onto each other by rotations and need mirroring before the analysis.

In 3D a curve or a surface has no such reference: reversing its direction turns it over.
Which side of a leaf is its upper surface is biological knowledge, which neither the shape nor the pose gives with certainty.
First-order registration therefore keeps the direction of the input in 3D, and inputs traced inconsistently need to be oriented alike.
Where the side carries no meaning, the shape can decide it through its skewness along the normal of the first ellipse; for a nearly flat shape that skewness is small, and noise can decide the side.
The same clockwise outline registered as a 2D outline and as a 3D curve at $z = 0$ therefore gives mirror images: 2D reverses its direction, while 3D keeps it and turns its plane over.

In ktch, first-order registration reverses clockwise 2D outlines and disks, and `reversal="never"` and `align_parameter=False` keep the direction of each input.
`orient_counterclockwise` orients 2D outlines before registration, and in 3D `reversal="align"` lets `sign_method` decide the side (see {ref}`how-to-2d-outline-registration` and {ref}`how-to-3d-side`).

### Checking a registration

A canonical form can be read from the coefficients themselves: after first-order registration the first harmonic is diagonal, with the semi-major axis first.
A correction applied afterwards, or coefficients from another program, can break it.
Which candidate each specimen sits on can be read by comparing every candidate of the specimen with a reference shape.
In ktch, `canonical_form_report` reads the canonical form, and `flip_distances` compares the candidates with a template.

## Statistical Analysis

After obtaining harmonic coefficients, standard multivariate methods apply:

### Principal Component Analysis

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=10)
pc_scores = pca.fit_transform(coefficients)
```

### Shape Reconstruction

Coefficients can be transformed back to outlines/surfaces for visualization:

```python
# Reconstruct outline from coefficients
reconstructed = efa.inverse_transform(coefficients)

# Reconstruct from modified PC scores
modified_coef = pca.inverse_transform(modified_scores)
reconstructed_shape = efa.inverse_transform(modified_coef)
```

ktch provides built-in plot functions for these visualizations; see {doc}`visualization` for details.

## Limitations

- Global description may miss local features
- Sensitive to outline/surface quality and sampling
- Normalization choices affect results

```{seealso}
- {doc}`morphometrics` for comparison with landmark methods
- {doc}`visualization` for the visualization pipeline design
- {doc}`../tutorials/harmonic/elliptic_Fourier_analysis` for practical examples
```

## References

- Kuhl, F. P., & Giardina, C. R. (1982). Elliptic Fourier features of a closed contour. Computer Graphics and Image Processing, 18(3), 236-258.
- Dryden, I. L., & Mardia, K. V. (2016). Statistical Shape Analysis: With Applications in R (2nd ed.). John Wiley & Sons.
- Crampton, J. S. (1995). Elliptic Fourier shape analysis of fossil bivalves. Lethaia, 28(2), 147-158.
- Godefroy, J. E., Bornert, F., Gros, C. I., & Constantinesco, A. (2012). Elliptical Fourier descriptors for contours in three dimensions: A new tool for morphometrical analysis in biology. Comptes Rendus Biologies, 335(3), 205-213. https://doi.org/10.1016/j.crvi.2011.12.004
- Shen, L., & Makedon, F. (2006). Spherical mapping for processing of 3D closed surfaces. Image and Vision Computing, 24(7), 743-761.
- Verrall, S. C., & Kakarala, R. (1998). Disk-harmonic coefficients for invariant pattern recognition. Journal of the Optical Society of America A, 15(2), 389.
- Shaqfa, M., Choi, G. P. T., Anciaux, G., & Beyer, K. (2025). Disk harmonics for analysing curved and flat self-affine rough surfaces and the topological reconstruction of open surfaces. Journal of Computational Physics, 522, 113578.

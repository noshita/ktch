---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

(how-to-2d-outline-registration)=

# 2D Outline Registration

Align 2D outlines by adjusting position, orientation, scale, and starting point before EFA.

```{code-cell} ipython3
import numpy as np
import scipy as sp

import matplotlib.pyplot as plt
import seaborn as sns

from ktch.datasets import load_outline_mosquito_wings
```

```{code-cell} ipython3
data_outline_mosquito_wings = load_outline_mosquito_wings(as_frame=True)
coords = data_outline_mosquito_wings.coords.to_numpy().reshape(-1,100,2)
```

## Translation

You can translate the coordinate values of outline data using list comprehension.

```{code-cell} ipython3
rng = np.random.default_rng()
dx = rng.normal(0, 1, size=coords.shape[0::2])
coords_translated = [coords[i] + dx[i] for i in range(len(coords))]
```

```{code-cell} ipython3
idx = 0

fig, ax = plt.subplots()
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax)
sns.lineplot(x=coords_translated[idx][:,0], y=coords_translated[idx][:,1], sort= False,estimator=None,ax=ax)
ax.set_aspect('equal')
print("displacement: ", dx[idx])
```

If the coordinate values are stored as `np.ndarray`, 
you can simply add the displacement vectors after `reshape(n_specimens, 1, n_dim)`.

```{code-cell} ipython3
coords_translated_array = coords + dx.reshape(dx.shape[0], 1, dx.shape[1])

idx = 0

fig, ax = plt.subplots()
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax)
sns.lineplot(x=coords_translated_array[idx][:,0], y=coords_translated_array[idx][:,1], sort= False,estimator=None,ax=ax)
ax.set_aspect('equal')
print("displacement: ", dx[idx])
```

## Scaling

```{code-cell} ipython3
s = rng.uniform(0.5,1.5, size=coords.shape[0])
coords_scaled = [s[i]*coords[i] for i in range(len(coords))]
```

```{code-cell} ipython3
idx = 0

fig, ax = plt.subplots()
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax)
sns.lineplot(x=coords_scaled[idx][:,0], y=coords_scaled[idx][:,1], sort= False,estimator=None,ax=ax)
ax.set_aspect('equal')
print("scale: ", s[idx])
```

If the coordinate values are stored as `np.ndarray`, 
you can simply add the displacement vectors after `reshape(n_specimens, 1, 1)`.

```{code-cell} ipython3
coords_scaled_arr = s.reshape(s.shape[0], 1, 1)*coords

idx = 0

fig, ax = plt.subplots()
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax)
sns.lineplot(x=coords_scaled_arr[idx][:,0], y=coords_scaled_arr[idx][:,1], sort= False,estimator=None,ax=ax)
ax.set_aspect('equal')
print("scale: ", s[idx])
```

## Rotation
We provide `rotation_matrix_2d` helper function to generate the rotation matrix.

Alternatively, you can use `scipy.spatial.transform.Rotation` or define by yourself.

```{code-cell} ipython3
from ktch.harmonic import rotation_matrix_2d
from scipy.spatial.transform import Rotation as R
```

```{code-cell} ipython3
theta = np.pi/4
print(rotation_matrix_2d(theta))
print(R.from_rotvec(theta*np.array([0,0,1])).as_matrix()[0:2,0:2])
print(np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta), np.cos(theta)]]))
```

```{code-cell} ipython3
theta = rng.uniform(0, 2*np.pi, size=coords.shape[0])
coords_rotated = [(rotation_matrix_2d(theta[i]) @ coords[i].T).T for i in range(len(coords))]
```

```{code-cell} ipython3
idx = 0

fig, ax = plt.subplots()
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax)
sns.lineplot(x=coords_rotated[idx][:,0], y=coords_rotated[idx][:,1], sort= False,estimator=None,ax=ax)
ax.set_aspect('equal')
print("theta: ", theta[idx])
```

When the coordinate values are stored as `np.ndarray`, 
the rotated array is calculated by applying the `matmul (@)` operator on the array of rotation matrixes transposed to `n_samples x n_dim x n_dim` and the array of the coordinate values transposed to `n_samples x n_dim x n_coordinates`.

```{code-cell} ipython3
coords_rotated_arr = (rotation_matrix_2d(theta).transpose(2, 0, 1) @ coords.transpose(0, 2, 1)).transpose(0, 2, 1)

idx = 0

fig, ax = plt.subplots()
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax)
sns.lineplot(x=coords_rotated_arr[idx][:,0], y=coords_rotated_arr[idx][:,1], sort= False,estimator=None,ax=ax)
ax.set_aspect('equal')
print("scale: ", s[idx])
```

## Changing the starting point
The starting point is often adjusted for aligning the outlines.

You can use the `numpy.roll` function for the purpose. `np.roll(coords, -k, axis=0)` makes `coords[k]` the first point, which aligns homologous points by their index.

The first point is not where the arclength parameter $t = 0$ falls. EFA treats an outline as closed, and when the last point does not repeat the first, $t = 0$ falls on the last point, one segment before the first (see the `X` parameter of `EllipticFourierAnalysis.transform`). To put `coords[k]` at $t = 0$ instead, roll by `-(k + 1)`, or close the outline by appending its first point.

```{code-cell} ipython3
new_staring_points = np.array([rng.integers(0,len(coord)) for coord in coords], dtype=int)
coords_changed_start = [np.roll(coords[i], -new_staring_points[i], axis=0) for i in range(len(coords))]
```

```{code-cell} ipython3
idx = 0

fig, ax = plt.subplots(1,2, figsize=(12,7))
sns.lineplot(x=coords[idx][:,0], y=coords[idx][:,1], sort= False,estimator=None,ax=ax[0])
sns.lineplot(x=coords_changed_start[idx][:,0], y=coords_changed_start[idx][:,1], 
             sort= False,color="C1",estimator=None,ax=ax[1])
ax[0].set_aspect('equal')
ax[1].set_aspect('equal')
print("starting point: ", new_staring_points[idx])
```

## Aligning the running direction

An outline can be traced counterclockwise or clockwise.
EFA's default registration (`registration="first_order"` with `align_parameter=True`) reverses clockwise outlines, and the direction does not change their coefficients.
The settings that keep the direction of each input (`align_parameter=False`, `reversal="never"`) and `registration="moment"` need the outlines traced alike, and the first two warn once per call when they are not.
Two kinds of specimens break the agreement:

- Mirror images, such as left and right organs.
  Mirror one side first, for example by negating its x coordinates, and homologous points then correspond.
- Outlines digitized in different directions.
  `orient_counterclockwise` traces an outline counterclockwise and keeps its first point, and homologous start points stay where they are.

Here a third of the wings are traced the other way round, as inconsistent digitization would leave them:

```{code-cell} ipython3
from ktch.harmonic import EllipticFourierAnalysis, orient_counterclockwise


def signed_area(coord):
    """Positive for a counterclockwise outline."""
    x, y = coord[:, 0], coord[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


coords_mixed = [c[::-1] if i % 3 == 0 else c for i, c in enumerate(coords)]
print("clockwise:", sum(signed_area(c) < 0 for c in coords_mixed))

coords_oriented = [orient_counterclockwise(c) for c in coords_mixed]
print("clockwise after orienting:", sum(signed_area(c) < 0 for c in coords_oriented))
```

The oriented outlines can then be registered with a setting that keeps their direction, without the warning:

```{code-cell} ipython3
efa = EllipticFourierAnalysis(n_harmonics=20, align_parameter=False)
coef = efa.fit_transform(coords_oriented)
```

The registration reads the direction from the first harmonic and `orient_counterclockwise` from the signed area of the points.
The two agree when the first-harmonic ellipse carries the sign of the area, as it does for most outlines.
They can disagree when that ellipse is very thin (see {func}`~ktch.harmonic.orient_counterclockwise`).

```{seealso}
- {doc}`../../tutorials/harmonic/elliptic_Fourier_analysis` for a complete EFA workflow
- {doc}`../../explanation/harmonic` for understanding harmonic-based normalization
- {ref}`how-to-3d-side` for the side of 3D curves and surfaces
```

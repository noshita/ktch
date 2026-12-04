# Test data

## SPHARM-PDM coefficient files

`*_SPHARM.coef` is SPHARM-PDM's output with the parameter sphere aligned
to the first-order ellipsoid (right-handed axes, no flip template).
`*_SPHARM_ellalign.coef` is the same specimen with the coordinates
additionally rotated onto the ellipsoid axes, degree 0 zeroed, no scaling. The pairs are regression fixtures for
`SphericalHarmonicRegistration(method="first_order", align_parameter=False)`.

| specimen | source | l_max | note |
|---|---|---|---|
| `andesred_07_allSegments` | potato tuber, ktch examples | 25 | raw only, near-symmetric |
| `B_keratocytes000703` | Simionato et al. (2021) red blood cells, `spharmDegree=15`, `subdiv=10` | 15 | clearly triaxial (semi-axis ratios 1.96, 1.56) |
| `0.33_echinocyte_I000346` | same | 15 | clearly triaxial (1.60, 2.15) |
| `-1.00_spherocyte000090` | same | 15 | near-symmetric, two shortest axes equal (1.12, 1.00) |
| `0.33_echinocyte_I000325` | same | 15 | near-symmetric, two longest axes equal (1.00, 2.09) |

Simionato, G. et al. (2021) Red blood cell phenotyping from 3D confocal
images using artificial neural networks. PLoS Computational Biology
17(5): e1008934. Coefficients computed with SPHARM-PDM.

## ImageJ ROI files

`cellphe_rois.zip` is a ROI set of six `.roi` files taken unchanged from the
data of Wiggins et al. (2023), which Phasefocus CATbox exported for tracked
breast cancer cells (Dryad, CC0 1.0). Each entry is named
`{frame}-{cell}.roi`, and each ROI stores the cell as its name and the frame
as its stack position. All are `traced` outlines with integer coordinates
that list boundary pixels.

| entry | source experiment | n_coords | note |
|---|---|---|---|
| `1-1`, `2-1` | `231 Docetaxel/2410A3` | 115, 115 | cell 1 in frames 1 and 2 |
| `1-10`, `2-10` | same | 89, 90 | cell 10 in frames 1 and 2 |
| `42-90` | same | 54 | touches the left edge of the image (x = 1) |
| `344-1067` | `231 Docetaxel/0410D3` | 1 | a single vertex |

The values the tests expect were read with roifile 2026.11.6.

Wiggins, L., Lord, A., Murphy, K. L., Lacy, S. E., O'Toole, P. J.,
Brackenbury, W. J. and Wilson, J. (2023) The CellPhe toolkit for cell
phenotyping using time-lapse imaging and pattern recognition. Nature
Communications 14, 1854. https://doi.org/10.1038/s41467-023-37447-3
Data: https://doi.org/10.5061/dryad.4xgxd25f0

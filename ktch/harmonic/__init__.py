"""
The :mod:`ktch.harmonic` module implements harmonic-based morphometrics.
"""

# Copyright 2020 Koji Noshita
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

# from ._polar_Fourier_analysis import PFA
from ._canonical_form import canonical_form_report
from ._disk_harmonic_analysis import (
    DiskHarmonicAnalysis,
    DiskHarmonicRegistration,
    disk_harm,
    xy2polar,
)
from ._elliptic_fourier_analysis import (
    EllipticFourierAnalysis,
    EllipticFourierRegistration,
    orient_counterclockwise,
    rotation_matrix_2d,
)
from ._flip_distances import flip_distances
from ._registration import SignAmbiguityWarning
from ._spherical_harmonic_analysis import (
    SphericalHarmonicAnalysis,
    SphericalHarmonicRegistration,
    rotate_spharm_coeffs,
    spharm,
    xyz2spherical,
)

__all__ = [
    "canonical_form_report",
    "DiskHarmonicAnalysis",
    "DiskHarmonicRegistration",
    "disk_harm",
    "xy2polar",
    "EllipticFourierAnalysis",
    "EllipticFourierRegistration",
    "flip_distances",
    "orient_counterclockwise",
    "rotation_matrix_2d",
    "SignAmbiguityWarning",
    "SphericalHarmonicAnalysis",
    "SphericalHarmonicRegistration",
    "rotate_spharm_coeffs",
    "spharm",
    "xyz2spherical",
]

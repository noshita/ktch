"""The ``parameterization`` argument shared by the harmonic descriptors."""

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


def check_parameterization(parameterization, *, methods, routed, name):
    """Check ``parameterization`` against the parameterization passed in.

    Parameters
    ----------
    parameterization : str
        The descriptor's ``parameterization``.
    methods : tuple of str
        The parameterizations the descriptor computes itself.
    routed : sequence or None
        The per-sample parameterizations passed to ``transform``, or ``None``
        where none was passed.
    name : str
        The name of the passed parameterization (``"t"``, ``"r_theta"``,
        ``"theta_phi"``).

    Returns
    -------
    str or None
        The method the descriptor computes, or ``None`` where it uses the
        passed parameterization or computes none.

    Raises
    ------
    ValueError
        For an unknown value, ``"precomputed"`` without a passed
        parameterization for every sample, or a method name with one.
    """
    valid = ("auto", "precomputed", *methods)
    if not isinstance(parameterization, str) or parameterization not in valid:
        raise ValueError(
            f"parameterization must be one of {list(valid)}, got {parameterization!r}."
        )
    if parameterization == "precomputed":
        if routed is None:
            raise ValueError(
                f"parameterization='precomputed' needs {name} for every sample. "
                f"Pass {name} to transform or fit_transform, or route it to "
                "this step."
            )
        missing = [i for i, value in enumerate(routed) if value is None]
        if missing:
            raise ValueError(
                f"parameterization='precomputed' needs {name} for every sample, "
                f"and {name} is None for samples {missing}. Pass their {name}, "
                "or use parameterization='auto'."
            )
        return None
    if parameterization == "auto":
        return None if routed is not None or not methods else methods[0]
    if routed is not None:
        raise ValueError(
            f"parameterization={parameterization!r} computes {name} itself, "
            f"and {name} was passed as well. Pass parameterization="
            f"'precomputed' to use the given {name}, or leave {name} out."
        )
    return parameterization

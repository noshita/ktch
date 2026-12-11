"""Names of the groups that registration removes, and their checks."""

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

from collections.abc import Iterable

# The codomain groups move the specimen in physical space; the parameter
# groups change its parameterization and leave it in place. A tuple of
# removed groups is always returned in this order.
GROUPS = (
    "translation",
    "rotation",
    "scale",
    "reflection",
    "parameter_rotation",
    "parameter_reflection",
)
CODOMAIN_GROUPS = GROUPS[:4]
PARAMETER_GROUPS = GROUPS[4:]

REFLECTION_NOT_IMPLEMENTED = (
    "Removing 'reflection' is not implemented: registration keeps the "
    "orientation (a proper rotation) in every method. To compare mirror "
    "images, mirror one side before registration."
)


def check_invariant_to(invariant_to):
    """Return ``invariant_to`` as ``"auto"`` or a tuple in :data:`GROUPS` order.

    Parameters
    ----------
    invariant_to : "auto" or iterable of str
        The groups to remove.

    Returns
    -------
    "auto" or tuple of str
        ``"auto"``, or the named groups without repeats, in the order of
        :data:`GROUPS`.

    Raises
    ------
    ValueError
        For a string other than ``"auto"``, a value that is not iterable, or
        an unknown group name.
    NotImplementedError
        For ``"reflection"``.
    """
    if isinstance(invariant_to, str):
        if invariant_to == "auto":
            return "auto"
        raise ValueError(
            f"invariant_to must be 'auto' or a sequence of group names, got "
            f"{invariant_to!r}. Write one group as a tuple, for example "
            f"({invariant_to!r},)."
        )
    if not isinstance(invariant_to, Iterable):
        raise ValueError(
            f"invariant_to must be 'auto' or a sequence of group names, got "
            f"{invariant_to!r}."
        )
    names = list(invariant_to)
    unknown = [name for name in names if name not in GROUPS]
    if unknown:
        raise ValueError(
            f"Unknown group names in invariant_to: {unknown}. Valid names: "
            f"{list(GROUPS)}."
        )
    if "reflection" in names:
        raise NotImplementedError(REFLECTION_NOT_IMPLEMENTED)
    return tuple(group for group in GROUPS if group in names)

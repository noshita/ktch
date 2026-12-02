"""Warnings that point at the caller's code."""

import os
import sys

import joblib
import sklearn

_KTCH_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
_SKIP = (
    _KTCH_DIR,
    os.path.dirname(os.path.abspath(sklearn.__file__)) + os.sep,
    os.path.dirname(os.path.abspath(joblib.__file__)) + os.sep,
)


def _inside(filename):
    path = os.path.abspath(filename)
    if path.startswith(_KTCH_DIR):
        # ktch's own tests are callers.
        return f"{os.sep}tests{os.sep}" not in os.sep + path[len(_KTCH_DIR) :]
    return path.startswith(_SKIP)


def user_stacklevel():
    """The ``stacklevel`` of the first frame outside ktch, scikit-learn and joblib.

    For :func:`warnings.warn` called by the function that calls this one.
    """
    frame, level = sys._getframe(1), 1
    while frame is not None and _inside(frame.f_code.co_filename):
        frame, level = frame.f_back, level + 1
    return level

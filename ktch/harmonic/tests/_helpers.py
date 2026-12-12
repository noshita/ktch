"""Helpers shared by the harmonic tests."""

import re
import warnings


def outcome(fn):
    """Output or error, with the warnings issued, of ``fn()``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = fn()
        except (ValueError, NotImplementedError) as err:
            result = err
    return result, [(w.category, str(w.message)) for w in caught]


def as_descriptor_message(message):
    """A registration class's message with its argument named as the descriptor's.

    The classes call the method argument ``method`` and the descriptors
    ``registration``; their messages name the argument of the estimator.
    """
    return re.sub(r"\bmethod(=| must)", r"registration\1", message)

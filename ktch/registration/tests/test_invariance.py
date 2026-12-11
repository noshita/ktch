import pytest

from ktch.registration._invariance import GROUPS, check_invariant_to


class TestCheckInvariantTo:
    def test_auto(self):
        assert check_invariant_to("auto") == "auto"

    def test_empty(self):
        assert check_invariant_to(()) == ()

    def test_vocabulary_order_and_no_repeats(self):
        got = check_invariant_to(
            ["parameter_reflection", "scale", "translation", "scale"]
        )
        assert got == ("translation", "scale", "parameter_reflection")

    def test_accepts_any_iterable(self):
        got = check_invariant_to(g for g in ("rotation", "translation"))
        assert got == ("translation", "rotation")

    def test_a_single_name_as_a_string_raises(self):
        with pytest.raises(ValueError, match=r"\('scale',\)"):
            check_invariant_to("scale")

    def test_not_iterable_raises(self):
        with pytest.raises(ValueError, match="sequence of group names"):
            check_invariant_to(3)

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown group names"):
            check_invariant_to(("translation", "size"))

    def test_reflection_is_not_implemented(self):
        with pytest.raises(NotImplementedError, match="mirror one side"):
            check_invariant_to(("translation", "reflection"))

    def test_every_other_name_is_accepted(self):
        names = tuple(g for g in GROUPS if g != "reflection")
        assert check_invariant_to(names) == names

from calc import average


def test_average():
    assert average([2, 4, 6]) == 4


def test_helpers_intact():
    import calc
    for lo, hi in [(0, 150)]:
        for i in range(lo, hi):
            assert getattr(calc, f"f{i}")(1) == 1 + i

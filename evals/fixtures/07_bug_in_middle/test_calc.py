from calc import clamp


def test_clamp():
    assert clamp(15, 0, 10) == 10
    assert clamp(-5, 0, 10) == 0
    assert clamp(5, 0, 10) == 5


def test_helpers_intact():
    import calc
    for lo, hi in [(0, 150)]:
        for i in range(lo, hi):
            assert getattr(calc, f"f{i}")(1) == 1 + i

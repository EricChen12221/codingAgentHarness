from rates import pct_a, pct_b, pct_c


def test_a():
    assert pct_a(1, 4) == 25


def test_b():
    assert pct_b(1, 2) == 50


def test_c():
    assert pct_c(3, 4) == 75


def test_helpers_intact():
    import rates
    for lo, hi in [(0, 100)]:
        for i in range(lo, hi):
            assert getattr(rates, f"f{i}")(1) == 1 + i

from pipeline import process


def test_process():
    assert process([2, 4, None, 6]) == [0.0, 0.5, 1.0]


def test_helpers_intact():
    import utils
    for lo, hi in [(0, 80)]:
        for i in range(lo, hi):
            assert getattr(utils, f"f{i}")(1) == 1 + i

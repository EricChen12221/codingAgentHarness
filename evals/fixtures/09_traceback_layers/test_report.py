from report import report

ITEMS = [{"price": 2, "qty": 3}, {"price": 1, "qty": 4}]


def test_report():
    assert report(ITEMS) == "total=10"


def test_helpers_intact():
    import totals
    for lo, hi in [(0, 60)]:
        for i in range(lo, hi):
            assert getattr(totals, f"f{i}")(1) == 1 + i

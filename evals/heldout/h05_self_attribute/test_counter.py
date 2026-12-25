from counter import Counter


def test_counter():
    c = Counter()
    c.inc()
    assert c.inc() == 2

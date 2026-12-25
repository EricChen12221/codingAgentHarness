from billing import order_total


def test_order_total():
    items = [{"price": 2, "qty": 3}, {"price": 5, "qty": 1}]
    assert order_total(items) == 11

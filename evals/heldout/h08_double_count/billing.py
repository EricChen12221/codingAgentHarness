from catalog import line_total


def order_total(items):
    return sum(line_total(i) * i["qty"] for i in items)

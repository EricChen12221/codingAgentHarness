def line_total(item):
    """Price of one order line: unit price times quantity."""
    return item["price"] * item["qty"]

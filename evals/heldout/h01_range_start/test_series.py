from series import squares_upto


def test_squares():
    assert squares_upto(3) == [1, 4, 9]
    assert squares_upto(1) == [1]

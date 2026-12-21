from utils import normalize


def process(values):
    cleaned = [v for v in values if v is not None]
    return normalize(cleaned)

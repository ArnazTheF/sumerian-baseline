from ..config import Config


def prepare(cfg: Config) -> dict:
    from .prepare_mt import prepare_mt

    return prepare_mt(cfg)

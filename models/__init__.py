from importlib import import_module

__all__ = ["HUB", "Classifier", "Transformer", "CharTfidf", "WordTfidf"]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = "models.tfidf" if name in ("CharTfidf", "WordTfidf") else "models._base"
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value

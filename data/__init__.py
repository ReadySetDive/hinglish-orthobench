"""Import the loaders from here, not from data.loaders: these fall back to reading the published files
directly (data/_raw.py) while data.loaders is still NotImplemented."""

from data import loaders
from data.schema import LABELS, Label, Row, Tweet  # noqa: F401  re-exported

def load_sentimix(*args, **kwargs):
        try:
            return loaders.load_sentimix(*args, **kwargs)
        except NotImplementedError:
            from data import _raw
            return _raw.load_sentimix_raw(*args, **kwargs)

def load_hinglishnorm(*args, **kwargs):
        try:
            return loaders.load_hinglishnorm(*args, **kwargs)
        except NotImplementedError:
            from data import _raw
            return _raw.load_hinglishnorm_raw(*args, **kwargs)

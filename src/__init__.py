import numpy as _np

# pytorch-lightning 1.8.3 references NumPy 1.x aliases removed in NumPy 2.
_ALIASES = {
    "Inf": _np.inf,
    "NaN": _np.nan,
    "NAN": _np.nan,
    "float": float,
    "int": int,
    "bool": bool,
}
for _alias, _value in _ALIASES.items():
    if not hasattr(_np, _alias):
        setattr(_np, _alias, _value)

import numpy as _np

# pytorch-lightning 1.8.3 still references NumPy 1.x aliases removed in NumPy 2.
for _alias, _value in {"Inf": _np.inf, "NaN": _np.nan, "NAN": _np.nan, "float": float, "int": int, "bool": bool}.items():
    if not hasattr(_np, _alias):
        setattr(_np, _alias, _value)

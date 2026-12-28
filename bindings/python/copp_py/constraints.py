from ._native import Constraints
from . import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_constraints.__doc__

__all__ = ["Constraints"]

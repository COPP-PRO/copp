from . import copp2_socp as copp2_socp
from . import copp3_socp as copp3_socp
from . import reach_set2 as reach_set2
from . import scp as scp
from . import topp2_ra as topp2_ra
from . import topp3_lp as topp3_lp
from . import topp3_socp as topp3_socp
from .. import _native

# The docstring is written in the extension module, with its Chinese translation.
__doc__ = _native._doc_solver.__doc__

__all__ = [
    "copp2_socp",
    "copp3_socp",
    "reach_set2",
    "scp",
    "topp2_ra",
    "topp3_lp",
    "topp3_socp",
]

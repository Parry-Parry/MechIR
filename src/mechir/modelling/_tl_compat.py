"""TransformerLens symbols this package uses, resolved for 4.x.

4.0 moved or removed most of what 2.x exposed at the top level. Only the
names mechir touches are re-exported, so import sites read the same
whichever version is installed and there is one place to look when the
next release moves something.

`get_act_name` is the load-bearing one: it keeps its semantics across the
two versions and only changed module, so hook names are identical.
"""

import transformer_lens as _tl

try:  # 2.x
    from transformer_lens.utils import get_act_name
except ModuleNotFoundError:  # 4.x renamed utils to utilities
    from transformer_lens.utilities import get_act_name

from transformer_lens.hook_points import HookPoint

HookedRootModule = _tl.HookedRootModule
ActivationCache = _tl.ActivationCache

__all__ = [
    "ActivationCache",
    "HookPoint",
    "HookedRootModule",
    "get_act_name",
]

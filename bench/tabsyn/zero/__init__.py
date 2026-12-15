"""The four calls TabSyn's `src` package makes of `libzero`, which needs Python below 3.12.

TabSyn's `src/deep.py` and `src/util.py` import `zero` for `random.get_state`, `random.set_state`,
`iter_batches` and `hardware.get_gpus_info`; `fit.py` puts `bench/tabsyn/` first on `sys.path`, so
the import resolves here. Neither the VAE, the diffusion model nor the draw calls any of them.
"""

from zero import hardware, random
from zero.batches import iter_batches


__all__ = ["hardware", "iter_batches", "random"]

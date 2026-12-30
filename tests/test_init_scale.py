"""--w-in-scale / --w-out-scale: 1.0 is bit-identical to before, other values only rescale W_in / W_out."""
import torch

from cmc.task import default_config
from cmc.train_cog import make_dale_model


def _sd(**kw):
    return make_dale_model(default_config(seed=0), n_neurons=32, seed=5, w_out_init="fanin", **kw).state_dict()


def test_default_scale_is_bit_identical():
    a, b = _sd(), _sd(w_in_scale=1.0, w_out_scale=1.0)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_scale_only_rescales_w_in_and_w_out():
    a, c = _sd(), _sd(w_in_scale=3.0, w_out_scale=4.0)
    assert torch.allclose(c["w_in"], 3.0 * a["w_in"])
    assert torch.allclose(c["w_out"], 4.0 * a["w_out"])
    for k in a:
        if k not in ("w_in", "w_out"):
            assert torch.equal(a[k], c[k]), k

"""infinit: the interfaces of the next round increase strictly from lambda_A to lambda_B.

The P_cross below is the first round (80 steps, 16 workers) of an oxDNA run. Its interfaces lie closer
together than a coarse lamres (0.06): rounding them would leave too few ensembles, so infinit kept them
unrounded, and the shift of the second-to-last one to (highest lambda reached - lamres) put it below the
one before it ("Your interfaces are not sorted!").
"""
import numpy as np
import pytest

from inftools.misc import infinit_helper as H

X = [1.02, 1.05319, 1.08469, 1.08578, 1.08625, 1.08768, 1.09447, 1.09763, 1.09999, 1.10038, 1.10086, 1.10164,
     1.1051, 1.10934, 1.11048, 1.11137, 1.11622, 1.11631, 1.11858, 1.1186, 1.12364, 1.12646, 1.1309, 1.1329,
     1.13598, 1.13808, 1.13994, 1.14378, 1.1444, 1.14903, 1.14938, 1.14939, 1.15041, 1.15357, 1.1541, 1.15539,
     1.15646, 1.15699, 1.15745, 1.16247, 1.20976, 1.2101, 1.2223, 1.23238, 1.23765, 1.2476, 1.27745, 1.30101,
     1.3665, 1.39374, 1.41431, 1.44718]
P = [1.0, 1.0, 0.9736, 0.9383, 0.89, 0.8787, 0.8026, 0.7343, 0.724, 0.6704, 0.6622, 0.6194, 0.6091, 0.5907,
     0.586, 0.5571, 0.5375, 0.5282, 0.4604, 0.4225, 0.4136, 0.3946, 0.3773, 0.364, 0.3578, 0.3367, 0.3216,
     0.3159, 0.3055, 0.2931, 0.2894, 0.2791, 0.2715, 0.2502, 0.1877, 0.1829, 0.1805, 0.1783, 0.1728, 0.1545,
     0.1512, 0.09871, 0.07594, 0.05661, 0.0331, 0.03128, 0.02932, 0.02109, 0.01647, 0.0151, 0.004008, 0.001308]


def _next_round(monkeypatch, tmp_path, lamres, workers=16):
    monkeypatch.chdir(tmp_path)
    first = [1.02] + [1.02 + (1.087 - 1.02) * (i + 1) / workers for i in range(workers - 1)] + [10.8]
    ran = {"simulation": {"interfaces": first, "shooting_moves": ["sh", "sh"] + ["wf"] * (len(first) - 2),
                          "tis_set": {}},
           "infinit": {"cstep": 0, "skip": 0.1, "pL": 0.3, "lamres": lamres},
           "output": {"data_file": "infretis_data.txt"}, "current": {"cstep": 80}, "runner": {"workers": workers}}
    monkeypatch.setattr(H, "read_toml", lambda f: ran)
    import inftools.tistools.combine_results as C
    import inftools.tistools.path_weights as W
    monkeypatch.setattr(C, "combine_data", lambda **kw: None)
    monkeypatch.setattr(W, "get_path_weights", lambda **kw: np.column_stack([X, P]))
    config = {"simulation": {"interfaces": list(first), "shooting_moves": [], "tis_set": {}},
              "infinit": {"cstep": 0, "pL": 0.3, "lamres": lamres}, "runner": {"workers": workers}}
    H.update_toml_interfaces(config)
    return config


@pytest.mark.parametrize("lamres", [0.06, 0.001])
def test_interfaces_increase(monkeypatch, tmp_path, lamres):
    c = _next_round(monkeypatch, tmp_path, lamres)
    intf = c["simulation"]["interfaces"]
    assert intf[0] == 1.02 and intf[-1] == 10.8
    assert all(a < b for a, b in zip(intf, intf[1:])), intf
    # every path of the top ensemble must be able to cross its interface
    assert intf[-2] <= X[-1] - lamres + 1e-12
    # infretis: n_workers <= n_ens - 1
    assert 16 <= len(intf) - 1
    assert len(c["simulation"]["shooting_moves"]) == len(intf)


def test_three_decimals_with_fine_lamres(monkeypatch, tmp_path):
    intf = _next_round(monkeypatch, tmp_path, 0.001)["simulation"]["interfaces"]
    assert all(round(v, 3) == pytest.approx(v, abs=1e-12) for v in intf), intf

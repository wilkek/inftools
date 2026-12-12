"""infinit, first round: interfaces on the lamres grid below the highest lambda of the [0+] path; a short
[0+] path gives a first round with fewer workers, and the next rounds get all of them back."""
import pytest
import tomli
import tomli_w

from inftools.misc import infinit_helper as H


def _check(inner, n0, lam_a, max_op, res):
    assert len(inner) == n0 - 1
    assert all(lam_a < v < max_op for v in inner)
    assert inner == sorted(set(inner))
    assert all(abs((v - lam_a) / res - round((v - lam_a) / res)) < 1e-6 for v in inner)


@pytest.mark.parametrize("lam_a,max_op", [(1.02, 1.0918), (0.09, 0.1385), (-10.8, -10.6499), (-15.66, -15.5853)])
def test_room_for_every_worker(lam_a, max_op):
    """The four b7n13b9 runs: the [0+] path leaves room for all 16 workers."""
    inner, n0 = H.first_round_interfaces(lam_a, max_op, 16, 0.001)
    assert n0 == 16
    _check(inner, n0, lam_a, max_op, 0.001)


@pytest.mark.parametrize("reach,n0", [(0.0105, 11), (0.004, 4), (0.001, 1), (0.0004, 1)])
def test_short_zero_path_fewer_workers(reach, n0):
    inner, got = H.first_round_interfaces(1.02, 1.02 + reach, 16, 0.001)
    assert got == n0
    _check(inner, got, 1.02, 1.02 + reach, 0.001)


def test_next_round_gets_all_workers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = {"runner": {"workers": 4, "wmdrun": ["0"] * 4},
             "simulation": {"interfaces": [1.02, 1.021, 1.022, 1.023, 10.8], "shooting_moves": ["sh"] * 2 + ["wf"] * 3},
             "infinit": {"cstep": 0, "workers": 16}}
    with open("infretis.toml", "wb") as fh:
        tomli_w.dump(first, fh)
    config = {"simulation": {"interfaces": [1.02] + [1.02 + 0.01 * i for i in range(1, 20)] + [10.8],
                             "shooting_moves": ["sh"] * 2 + ["wf"] * 19},
              "infinit": {"cstep": 1, "workers": 16}}
    H.update_toml(config)
    with open("infretis.toml", "rb") as fh:
        out = tomli.load(fh)
    assert out["runner"]["workers"] == 16 and out["runner"]["wmdrun"] == ["0"] * 16
    assert len(out["simulation"]["interfaces"]) - 1 >= 16

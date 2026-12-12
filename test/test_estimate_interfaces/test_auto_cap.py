"""infinit [infinit] auto_cap: interface_cap at lambda_90, the lowest lambda from which >= 90 % of the
paths go on to lambda_B; no interfaces above it."""
import numpy as np

from inftools.misc import infinit_helper as H


def _pcross():
    # barrier around 6, flat (committed) from 7.2 on: P(B|7.2) = 1
    x = np.linspace(0.85, 9.5, 400)
    p = np.exp(-1.6 * np.clip(x - 0.85, 0, 7.2 - 0.85))
    return x, p


def test_auto_interface_cap_values():
    x, p = _pcross()
    cap = H.auto_interface_cap(x, p, 0.85, 9.1, 0.05)
    assert cap is not None and 7.0 <= cap <= 7.2
    assert abs(cap / 0.05 - round(cap / 0.05)) < 1e-9          # on the lamres grid
    # not reached lambda_B yet: no cap
    assert H.auto_interface_cap(x[x < 5], p[x < 5], 0.85, 9.1, 0.05) is None
    # no plateau: the cap lands right below lambda_B (ln(1/0.9)/1.6 = 0.066 below it)
    p2 = np.exp(-1.6 * (x - 0.85))
    assert H.auto_interface_cap(x, p2, 0.85, 9.1, 0.05) == 9.0
    # within lamres of lambda_B: no cap
    assert H.auto_interface_cap(x, p2, 0.85, 9.1, 0.1) is None


def _run(monkeypatch, tmp_path, x, p, tis_set, auto=True):
    monkeypatch.chdir(tmp_path)
    ran = {"simulation": {"interfaces": [0.85, 4.0, 9.1], "shooting_moves": ["sh", "sh", "wf"],
                          "tis_set": dict(tis_set)},
           "infinit": {"cstep": 0, "skip": 0.1, "pL": 0.3, "lamres": 0.05},
           "output": {"data_file": "infretis_data.txt"}, "current": {"cstep": 20}, "runner": {"workers": 2}}
    monkeypatch.setattr(H, "read_toml", lambda f: ran)
    import inftools.tistools.combine_results as C
    import inftools.tistools.path_weights as W
    monkeypatch.setattr(C, "combine_data", lambda **kw: None)
    monkeypatch.setattr(W, "get_path_weights", lambda **kw: np.column_stack([x, p]))
    config = {"simulation": {"interfaces": [0.85, 9.1], "shooting_moves": ["sh", "sh"], "tis_set": dict(tis_set)},
              "infinit": {"cstep": 0, "pL": 0.3, "lamres": 0.05, "auto_cap": auto}, "runner": {"workers": 2}}
    H.update_toml_interfaces(config)
    return config


def test_auto_cap_sets_cap_and_bounds_interfaces(monkeypatch, tmp_path):
    x, p = _pcross()
    c = _run(monkeypatch, tmp_path, x, p, {})
    cap = c["simulation"]["tis_set"]["interface_cap"]
    assert 7.0 <= cap <= 7.2
    assert all(v <= cap for v in c["simulation"]["interfaces"][:-1])
    assert c["simulation"]["interfaces"][-1] == 9.1


def test_auto_cap_removes_stale_cap(monkeypatch, tmp_path):
    x, p = _pcross()
    c = _run(monkeypatch, tmp_path, x[x < 5], p[x < 5], {"interface_cap": 3.0})
    assert "interface_cap" not in c["simulation"]["tis_set"]


def test_no_auto_cap_keeps_manual_cap(monkeypatch, tmp_path):
    x, p = _pcross()
    c = _run(monkeypatch, tmp_path, x, p, {"interface_cap": 5.0}, auto=False)
    assert c["simulation"]["tis_set"]["interface_cap"] == 5.0
    assert all(v <= 5.0 for v in c["simulation"]["interfaces"][:-1])

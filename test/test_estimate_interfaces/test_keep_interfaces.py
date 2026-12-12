"""infinit: when P_cross cannot place interfaces, the next round keeps the interfaces of the round that ran."""
import numpy as np

from inftools.misc import infinit_helper as H


def _run(monkeypatch, tmp_path, x, p):
    monkeypatch.chdir(tmp_path)
    ran = {"simulation": {"interfaces": [0.85, 4.0, 9.1], "shooting_moves": ["sh", "sh", "wf"],
                          "tis_set": {}},
           "infinit": {"cstep": 0, "skip": 0.1, "pL": 0.3, "lamres": 0.05},
           "output": {"data_file": "infretis_data.txt"}, "current": {"cstep": 20}, "runner": {"workers": 2}}
    monkeypatch.setattr(H, "read_toml", lambda f: ran)
    import inftools.tistools.combine_results as C
    import inftools.tistools.path_weights as W
    monkeypatch.setattr(C, "combine_data", lambda **kw: None)
    monkeypatch.setattr(W, "get_path_weights", lambda **kw: np.column_stack([x, p]))
    # read before the first round: only lambda_A and lambda_B
    config = {"simulation": {"interfaces": [0.85, 9.1], "shooting_moves": ["sh", "sh"], "tis_set": {}},
              "infinit": {"cstep": 0, "pL": 0.3, "lamres": 0.05}, "runner": {"workers": 2}}
    H.update_toml_interfaces(config)
    return config


def test_all_zero_keeps_round_interfaces(monkeypatch, tmp_path):
    c = _run(monkeypatch, tmp_path, [0.85, 0.9, 1.0], [1.0, 0.0, 0.0])
    assert c["simulation"]["interfaces"] == [0.85, 4.0, 9.1]
    assert c["simulation"]["shooting_moves"] == ["sh", "sh", "wf"]


def test_no_decay_keeps_round_interfaces(monkeypatch, tmp_path):
    c = _run(monkeypatch, tmp_path, [0.85, 0.9, 1.0], [1.0, 1.0, 1.0])
    assert c["simulation"]["interfaces"] == [0.85, 4.0, 9.1]

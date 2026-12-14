"""infinit: lambda_B moved further into B when the paths reaching it are not committed ([infinit]
auto_lambda_b), extra setup rounds before production ([infinit] extra_rounds), changes by hand
(infinit_edits.toml) and the path pick after lambda_B moved."""
import numpy as np
import tomli_w

from inftools.misc import infinit_helper as H


def _steep():
    # still falling steeply right up to lambda_B = 6.0: lambda_B on the barrier
    x = np.linspace(0.2, 6.1, 300)
    return x, np.exp(-2.0 * (x - 0.2))


def _flat():
    # committed from 4.5 on
    x = np.linspace(0.2, 6.1, 300)
    return x, np.exp(-2.0 * np.clip(x - 0.2, 0, 4.3))


def test_commitment_verdicts():
    x, p = _steep()
    c = H.lambda_b_commitment(x, p, 0.2, 6.0)
    assert c["verdict"] == "not committed" and c["lambda_50"] < 6.0
    x, p = _flat()
    assert H.lambda_b_commitment(x, p, 0.2, 6.0)["verdict"] == "committed"
    assert H.lambda_b_commitment(x[x < 4], p[x < 4], 0.2, 6.0)["verdict"] == "not reached"


def test_commitment_matches_designer_check():
    try:
        from infretis.tools.designer import commit
    except ImportError:
        return
    x, p = _steep()
    a, b = H.lambda_b_commitment(x, p, 0.2, 6.0), commit.check(x, p, 0.2, 6.0)
    assert a["verdict"] == b["verdict"] and abs(a["lambda_90"] - b["lambda_90"]) < 1e-12


def test_next_lambda_b():
    # one guess (quantile of B's MD) at a time; none without guesses or beyond the last one
    assert H.next_lambda_b(6.0, [6.2, 6.7, 9.5], 0.001) == 6.2
    assert H.next_lambda_b(6.2, [6.2, 6.7, 9.5], 0.001) == 6.7
    assert H.next_lambda_b(9.5, [6.2, 6.7, 9.5], 0.001) is None
    assert H.next_lambda_b(6.0, None, 0.001) is None
    assert H.next_lambda_b(6.0, [6.7], 0.001, lam_max=6.3) == 6.3


def test_count_reached(tmp_path):
    f = tmp_path / "d.txt"
    f.write_text("# pn len max\n\t1\t10\t5.9\t----\n\t2\t10\t6.1\t1.0\n\t3\t10\t6.0\t1.0\n")
    assert H.count_reached(str(f), 6.0) == 2 and H.count_reached(str(tmp_path / "none"), 6.0) is None


def _run(monkeypatch, tmp_path, x, p, rounds, cstep, infinit=None, combo_intf=None):
    monkeypatch.chdir(tmp_path)
    ran = {"simulation": {"interfaces": [0.2, 2.0, 4.0, 6.0], "shooting_moves": ["sh", "sh", "wf", "wf"],
                          "tis_set": {}},
           "infinit": {"cstep": cstep, "skip": 0.1, "pL": 0.3, "lamres": 0.001, "steps_per_iter": list(rounds)},
           "output": {"data_file": "infretis_data.txt"}, "current": {"cstep": rounds[cstep]}, "runner": {"workers": 2}}
    reads = {}

    def read_toml(f):
        f = str(f)
        if f == "infinit_edits.toml" or f.startswith("combo_"):
            import tomli
            with open(f, "rb") as fh:
                return tomli.load(fh)
        reads[f] = reads.get(f, 0) + 1
        return ran
    monkeypatch.setattr(H, "read_toml", read_toml)
    import inftools.tistools.combine_results as C
    import inftools.tistools.path_weights as W
    combined = {}
    monkeypatch.setattr(C, "combine_data", lambda **kw: combined.update(kw))
    monkeypatch.setattr(W, "get_path_weights", lambda **kw: np.column_stack([x, p]))
    if combo_intf is not None:
        with open(tmp_path / f"combo_{cstep}.toml", "wb") as fh:
            tomli_w.dump({"simulation": {"interfaces": combo_intf}}, fh)
        (tmp_path / f"combo_{cstep}.txt").write_text("")
    config = {"simulation": {"interfaces": [0.2, 2.0, 4.0, 6.0], "shooting_moves": ["sh", "sh", "wf", "wf"],
                             "tis_set": {}},
              "infinit": {"cstep": cstep, "pL": 0.3, "lamres": 0.001, "steps_per_iter": list(rounds),
                          **(infinit or {})},
              "runner": {"workers": 2}}
    n_b = (infinit or {}).pop("_n_reached", 30) if infinit else 30
    with open(tmp_path / f"combo_{cstep+1}.txt", "w") as fh:
        fh.writelines(f"\t{i}\t10\t{config['simulation']['interfaces'][-1] + 0.01}\n" for i in range(n_b))
    H.update_toml_interfaces(config)
    return config, combined


def test_lambda_b_moves_and_extra_round(monkeypatch, tmp_path):
    x, p = _steep()
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 1000], 1,
                {"auto_lambda_b": True, "lambda_b_guesses": [6.2, 6.7, 9.5], "extra_rounds": 3})
    assert c["simulation"]["interfaces"][-1] == 6.2
    assert c["infinit"]["lambda_b_moves"] == [[1, 6.0, 6.2]]
    # the next round would have been production: one more setup round of the same length first
    assert c["infinit"]["steps_per_iter"] == [10, 40, 40, 1000] and c["infinit"]["extra_rounds_done"] == 1
    assert all(v < 6.0 for v in c["simulation"]["interfaces"][:-1])   # none above the old lambda_B


def test_no_move_with_few_paths_or_too_many_moves(monkeypatch, tmp_path):
    x, p = _steep()
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 1000], 1,
                {"auto_lambda_b": True, "lambda_b_guesses": [6.2, 6.7], "_n_reached": 5})
    assert c["simulation"]["interfaces"][-1] == 6.0
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1,
                {"auto_lambda_b": True, "lambda_b_guesses": [6.2, 6.7], "lambda_b_moves": [[0, 5.0, 5.5], [1, 5.5, 6.0]]})
    assert c["simulation"]["interfaces"][-1] == 6.0
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1, {"auto_lambda_b": True})   # no guesses
    assert c["simulation"]["interfaces"][-1] == 6.0


def test_no_move_without_auto_or_when_committed(monkeypatch, tmp_path):
    x, p = _steep()
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 1000], 1)
    assert c["simulation"]["interfaces"][-1] == 6.0 and c["infinit"]["steps_per_iter"] == [10, 40, 1000]
    x, p = _flat()
    # committed: never further into B; it moves back towards A instead (one setup round with it first)
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 1000], 1, {"auto_lambda_b": True, "extra_rounds": 3})
    assert c["simulation"]["interfaces"][-1] < 6.0 and c["infinit"]["steps_per_iter"] == [10, 40, 40, 1000]
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 1000], 1, {"auto_lambda_b": True, "extra_rounds": 3,
                                                                  "lambda_b_max_moves_down": 0})
    assert c["simulation"]["interfaces"][-1] == 6.0 and c["infinit"]["steps_per_iter"] == [10, 40, 1000]


def test_extra_rounds_until_lambda_b_is_reached(monkeypatch, tmp_path):
    x, p = _flat()
    keep = x < 4.5
    c, _ = _run(monkeypatch, tmp_path, x[keep], p[keep], [10, 40, 1000], 1, {"extra_rounds": 2})
    assert c["infinit"]["steps_per_iter"] == [10, 40, 40, 1000]
    # all extra rounds used: on to production
    c, _ = _run(monkeypatch, tmp_path, x[keep], p[keep], [10, 40, 40, 40, 1000], 3,
                {"extra_rounds": 2, "extra_rounds_done": 2})
    assert c["infinit"]["steps_per_iter"] == [10, 40, 40, 40, 1000]
    # not the round before production: nothing added
    c, _ = _run(monkeypatch, tmp_path, x[keep], p[keep], [10, 40, 1000], 0, {"extra_rounds": 2})
    assert c["infinit"]["steps_per_iter"] == [10, 40, 1000]


def test_edits_by_hand(monkeypatch, tmp_path):
    x, p = _flat()
    (tmp_path / "infinit_edits.toml").write_text('lambda_b = 6.4\ninterface_cap = 5.5\n')
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1, {"auto_cap": True})
    assert c["simulation"]["interfaces"][-1] == 6.4
    assert c["simulation"]["tis_set"]["interface_cap"] == 5.5 and not c["infinit"]["auto_cap"]
    assert not (tmp_path / "infinit_edits.toml").exists() and (tmp_path / "infinit_edits_1.applied.toml").exists()


def test_combo_restarts_after_lambda_b_moved(monkeypatch, tmp_path):
    x, p = _flat()
    _, comb = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1, combo_intf=[0.2, 3.0, 5.5])
    assert comb["tomls"] == ["restart.toml"]
    _, comb = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1, combo_intf=[0.2, 3.0, 6.0])
    assert comb["tomls"] == ["combo_1.toml", "restart.toml"]


def test_path_pick_skips_paths_ending_at_old_lambda_b():
    from inftools.exercises.puckering import _ends_ok
    intf = [0.2, 2.0, 6.7]
    to_old_b = np.array([[0, 0.1], [1, 3.0], [2, 6.05]])
    to_a = np.array([[0, 0.1], [1, 3.0], [2, 0.1]])
    to_b = np.array([[0, 0.1], [1, 3.0], [2, 6.8]])
    assert not _ends_ok(to_old_b, intf) and _ends_ok(to_a, intf) and _ends_ok(to_b, intf)


def test_interfaces_converged():
    old = [0.2, 1.0, 2.0, 4.0, 6.0]
    assert H.interfaces_converged(old, [0.2, 1.05, 2.1, 4.1, 6.0], 0.2)
    assert not H.interfaces_converged(old, [0.2, 1.3, 2.0, 4.0, 6.0], 0.2)
    assert not H.interfaces_converged(old, [0.2, 1.0, 2.0, 6.0], 0.2)
    assert not H.interfaces_converged(old, old, 0)


def test_converged_drops_setup_rounds():
    c = {"simulation": {"interfaces": [0.2, 1.02, 2.0, 4.0, 6.0]},
         "infinit": {"steps_per_iter": [10, 40, 100, 400, 1000], "converged_tol": 0.2}}
    assert H.drop_converged_rounds(c, [0.2, 1.0, 2.0, 4.0, 6.0], 1, True)
    assert c["infinit"]["steps_per_iter"] == [10, 40, 1000] and c["infinit"]["dropped_rounds"] == [100, 400]
    # not when lambda_B is not reached / not committed, after the first round, or right before production
    for cstep, ok in ((1, False), (0, True), (3, True)):
        c = {"simulation": {"interfaces": [0.2, 1.02, 2.0, 4.0, 6.0]},
             "infinit": {"steps_per_iter": [10, 40, 100, 400, 1000], "converged_tol": 0.2}}
        assert not H.drop_converged_rounds(c, [0.2, 1.0, 2.0, 4.0, 6.0], cstep, ok)
        assert c["infinit"]["steps_per_iter"] == [10, 40, 100, 400, 1000]


def test_extra_round_when_pcross_grid_has_zeros_beyond(monkeypatch, tmp_path):
    x, p = _flat()
    p = np.where(x < 4.5, p, 0.0)   # the grid goes on to 6.1, the paths only to 4.5
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 1000], 1, {"extra_rounds": 2})
    assert c["infinit"]["steps_per_iter"] == [10, 40, 40, 1000]


def test_commitment_with_a_gap_below_lambda_b():
    # few paths (CsPbBr3 Br_i at 500 K, setup round 2): no path maximum between 2.277 and lambda_B = 3.0,
    # every path past 2.277 went on to lambda_B. That is committed, not "lambda_90 = lambda_B".
    x = np.array([2.101, 2.19459, 2.20862, 2.23799, 2.24096, 2.24604, 2.2511, 2.2534, 2.25475, 2.27727,
                  3.00293, 3.01046, 3.06411])
    p = np.array([1.0, 0.65886, 0.59866, 0.57860, 0.53846, 0.51839, 0.37793, 0.35786, 0.29766, 0.27759,
                  0.23746, 0.17888, 0.01])
    c = H.lambda_b_commitment(x, p, 2.101, 3.0)
    assert abs(c["lambda_90"] - 2.27727) < 1e-9 and c["verdict"] == "committed"
    assert H.auto_interface_cap(x, p, 2.101, 3.0, 0.001) == 2.277


def test_lambda_b_moves_back_when_the_paths_are_committed_before_it(monkeypatch, tmp_path):
    # P_cross flat from 4.5 on, lambda_B = 6.0: from ~4.5 on every path goes on to 6.0, so lambda_B moves back there
    x, p = _flat()
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1, {"auto_lambda_b": True})
    new = c["simulation"]["interfaces"][-1]
    assert 4.45 <= new <= 4.6 and c["infinit"]["lambda_b_moves"][-1] == [1, 6.0, new]
    assert all(v < new for v in c["simulation"]["interfaces"][:-1])
    # once only (lambda_b_max_moves_down)
    c, _ = _run(monkeypatch, tmp_path, x, p, [10, 40, 400, 1000], 1,
                {"auto_lambda_b": True, "lambda_b_moves": [[0, 5.0, 6.0], [1, 6.0, 5.0], [1, 5.0, 6.0]]})
    assert c["simulation"]["interfaces"][-1] == 6.0
    # still falling at lambda_B, or a gain below 10 %: stays
    xs, ps = _steep()
    assert H.lower_lambda_b(xs, ps, 0.2, 6.0) is None
    x2 = np.linspace(0.2, 6.1, 300)
    assert H.lower_lambda_b(x2, np.exp(-2.0 * np.clip(x2 - 0.2, 0, 5.6)), 0.2, 6.0) is None

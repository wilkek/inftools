import shutil

import pathlib as pl

PHRASES = [
    ["Infinit mode:", "Engaging endless loops with ∞RETIS",],
    ["Infinitely fast from A to B","with ∞RETIS"],
    ["Infinit mode:", "Engaging endless loops with ∞RETIS",],
    ["Installing the infinite improbability drive ...", "∞RETIS is allready installed!",],
    ["Solving the time warp", "in digital chemical discoveries",],
    ["Performing infinite swaps", "no molecules are harmed in this exchange!",],
    ["Asynchronous mode enabled", "because who has time for synchronization?",],
    ["Pushing for transitions", "molecules, please keep your seatbelts fastened!",],
    ["Propagating forwards and backwards in time", " please hold on to your atoms!",],
    ["Fluxing through rare events",  "with ∞RETIS",],
    ["Taking molecular strolls in parallel", "with ∞RETIS",],
    ["Shooting through the void", "with ∞RETIS",],
    ["Infinit /ˈɪnfɪnət/ (adjective)", "limitless or endless in space, extent, or size"]
]

def set_default_infinit(config):
    """
    TODO:
        check before startup that no folders runi exist.
        Dont move infretis.toml to runi, because if we remove we delete
            the toml. Dont move any infretis.toml, just copy.
        infretis_data_i.txt file is not update in config at runtime

    """
    import numpy as np
    interfaces = np.array(config["simulation"]["interfaces"])
    # set some default values first
    pL = config["infinit"].get("pL", 0.3)
    assert 0 <  pL < 1, "pL must be greater than 0 and less than 1"
    config["infinit"]["pL"] = pL

    err_msg = "'nskip' in [infinit] is replaced with 'skip', which is a fraction"
    assert "nskip" not in config["infinit"].keys(), err_msg

    # Check if we use multi-resolition wire-fencing.
    # For now, we either use 'wf' in all ensembles or 'mwf' in all ensembles
    # based on wether the keywords 'mwf_nsubpath' and 'mwf_subcycle_small' are
    # specified.
    mwf_subcycle_small = config["simulation"]["tis_set"].get("mwf_subcycle_small", None)
    mwf_nsubpath = config["simulation"]["tis_set"].get("mwf_nsubpath", None)
    # both mwf keywords specified
    if (mwf_nsubpath != None and mwf_subcycle_small != None):
        config["infinit"]["use_mwf"] = True
    # no keyworkds specified
    elif (mwf_nsubpath == None and mwf_subcycle_small == None):
        config["infinit"]["use_mwf"] = False
    else:
        raise ValueError("To use multi-resolution wire-fencing, both"
                         " 'mwf_nsubpath' and 'mwf_subcycle_small' need to be"
                         " specified.")

    skip = config["infinit"].get("skip", 0.1)
    assert 0 <= skip < 1, "'skip' should be a fraction between 0 and 1!"
    config["infinit"]["skip"] = skip

    # smallest lamres possible is 1e-5 (based on infretis_data.txt resolution)
    lamres = config["infinit"].get("lamres", 0.001)
    assert lamres >= 1e-5, "'lamres' must be >= 1e-5"
    config["infinit"]["lamres"] = lamres

    cstep = config["infinit"].get("cstep",-1)
    config["infinit"]["cstep"] = cstep
    if cstep == -1:
        assert len(interfaces) == 2, "Define 2 interfaces!"
        err_msg = "No 'initial_conf' specified in [infinit]"
        assert "initial_conf" in config["infinit"].keys(), err_msg
        init_conf = pl.Path(config["infinit"]["initial_conf"])
        err_msg = f"'initial_conf' {init_conf.resolve()} does not exist!"
        assert init_conf.exists(), err_msg

    # check that interfaces are multiples of lamres
    # but skip for first iteration
    if cstep not in [-1,0]:
        rounded_intf = np.round(np.floor(np.round(interfaces/lamres,decimals=10))*lamres, decimals=10)
        err_intf = np.where(rounded_intf != interfaces)[0]
        err_msg = (
            f"Interfaces {interfaces[err_intf]} are not multiples of "
            f"lamres={lamres}"
            )
        assert len(err_intf)==0, err_msg


    steps_per_iter = config["infinit"]["steps_per_iter"]
    config["infinit"]["steps_per_iter"] = steps_per_iter

    assert cstep < len(steps_per_iter), "Nothing to do"
    if not np.all(np.array(steps_per_iter[max(cstep,0):])
            >= config["runner"]["workers"]):
        raise ValueError("The number of infretis steps in steps_per_iter"
                " has to be larger or equal to the number of workers!")

    if config["output"]["delete_old"]:
        keep_max = config["output"].get("keep_maxop_trajs", False)
        assert keep_max, "Cant have delete_old=true and keep_maxop_trajs=false"
    assert config["output"].get("delete_old_all", False) == False
    if cstep > 0:
        print(f"Restarting infinit from iteration {cstep}.")

    return config["infinit"]

def read_toml(toml):
    import tomli
    toml = pl.Path(toml)
    if toml.exists():
        with open(toml, "rb") as rfile:
            config = tomli.load(rfile)
        return config
    else:
        return False

def write_toml(config, toml):
    import tomli_w
    with open(toml, "wb") as wfile:
        tomli_w.dump(config, wfile)

def infretisrun_internal(runfile):
    import logging
    import infretis.bin
    infretis.bin.internalrun(runfile)
    # needed to not run multiple times to same sim.log
    # when using infretis.bin.internalrun
    logger = logging.getLogger("main")
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

def run_infretis_ext(steps):
    """Run infretis.

    Returns True if successful run, else False.
    """
    import numpy as np
    c0 = read_toml("infretis.toml")
    c1 = read_toml("restart.toml")
    if c1 and c0["infinit"]["cstep"] == c1["infinit"]["cstep"] and len(c0["simulation"]["interfaces"])==len(c1["simulation"]["interfaces"]) and np.allclose(c0["simulation"]["interfaces"],c1["simulation"]["interfaces"]):
        print("Running with restart.toml")
        c1["simulation"]["steps"] = steps
        # might have updated steps_per_iter
        c1["infinit"]["steps_per_iter"] = c0["infinit"]["steps_per_iter"]
        write_toml(c1, "restart.toml")
        infretisrun_internal("restart.toml")
    else:
        print("Running with infretis.toml")
        c0["simulation"]["steps"] = steps
        write_toml(c0, "infretis.toml")
        infretisrun_internal("infretis.toml")
    # check if successful run
    c1 = read_toml("restart.toml")
    if not c1:
        print(" *** Did not find restart.toml after infretisrun.")
        print(" *** Something prevented infretis from starting")
        return False
    completed_steps = c1["current"]["cstep"]
    c1_infinit_cstep = c1["infinit"]["cstep"]
    c0_infinit_cstep = c0["infinit"]["cstep"]
    if not c1_infinit_cstep == c0_infinit_cstep:
        print(f" *** restart.toml {c1_infinit_cstep} != {c0_infinit_cstep} infretis.toml")
        print(" *** 'cstep' in [infinit] differ between restart.toml and infretis.toml")
        return False
    if not c1["infinit"]["steps_per_iter"][c1_infinit_cstep] == completed_steps:
        print(" *** infretisrun did not complete all steps.")
        return False

    return True

def _keep_interfaces(config, config1):
    """Continue with the interfaces of the round that just ran (restart.toml).

    ``config`` was read before the first round, which runs with one extra interface per worker
    (zero paths, cstep -1): keeping *its* [lambda_A, lambda_B] would give n_workers > n_ens - 1
    and infretis stops with "Too many workers defined!".
    """
    lam_b = config["simulation"]["interfaces"][-1]   # lambda_B of the next round (it may have moved)
    config["simulation"]["interfaces"] = list(config1["simulation"]["interfaces"])
    intf = config["simulation"]["interfaces"]
    if lam_b > intf[-2]:
        intf[-1] = lam_b
    config["simulation"]["shooting_moves"] = list(
        config1["simulation"].get("shooting_moves") or ["sh", "sh"] + ["wf"] * (len(intf) - 2))


def first_round_interfaces(lam_a, max_op, nworkers, lamres):
    """Interior interfaces of the first infinit round and its number of workers.

    The [0+] path is copied into every ensemble, so every interface lies below its highest lambda
    (max_op). They are spread evenly over the lamres grid lambda_A + j * lamres; when the path does not
    reach far enough for one interface per worker, the first round runs with fewer workers (one less
    than the ensembles; update_toml gives the next rounds all of them back).
    """
    import math
    # grid points strictly between lambda_A and max_op
    room = max(0, math.ceil(round((max_op - lam_a) / lamres, 9)) - 1)
    n0 = max(1, min(nworkers, room + 1))
    inner = []
    for k in range(1, n0):
        j = max(1, min(room, round(k * (room + 1) / n0)))
        inner.append(round(lam_a + j * lamres, 10))
    inner = sorted(set(inner))
    return inner, len(inner) + 1


def _step_start(x, ok):
    """P_cross is a step function with a point at every path maximum and flat in between: the lambda from
    which the first point with ``ok`` holds is the point before it (x[0] when the first point is ok)."""
    import numpy as np
    i = int(np.argmax(ok))
    return float(x[i - 1] if i > 0 else x[0])


def auto_interface_cap(x, p, lam_a, lam_b, lamres=0.001, level=0.9):
    """The interface cap from a crossing probability: lambda_90, the lowest lambda from which at least
    ``level`` of the paths crossing it go on to lambda_B, P_cross(lambda_B) / P_cross(lambda) >= level.

    Above it the paths are committed to B: wire-fencing sub-paths there mostly run into B and back
    (B -> B), so they stop at the cap, and no interfaces are placed above it. None (no cap, i.e. lambda_B)
    while no path has reached lambda_B yet or when lambda_90 lies within lamres of lambda_B.
    """
    import numpy as np
    x, p = np.asarray(x, float), np.asarray(p, float)
    keep = p > 0
    x, p = x[keep], p[keep]
    if not len(x) or x[-1] < lam_b - 1e-12:
        return None
    p_b = float(p[int(np.searchsorted(x, lam_b - 1e-12))])   # step function: see lambda_b_commitment
    ok = p <= p_b / level * (1 + 1e-12)
    if not ok.any():
        return None
    cap = round(float(np.floor(round(_step_start(x, ok) / lamres, 10)) * lamres), 10)
    if not lam_a < cap < lam_b - lamres:
        return None
    return cap


COMMIT_LEVEL = 0.9   # P(lambda_B | lambda) that counts as committed
FLAT_OK = 5.0        # flattening from which lambda_B counts as committed
FLAT_MIN = 1.5       # below: P_cross falls at lambda_B as fast as on average (not committed)


def lambda_b_commitment(x, p, lam_a, lam_b, level=COMMIT_LEVEL):
    """Are the paths that reach lambda_B committed before they get there?

    P(lambda_B | lambda) = P_cross(lambda_B) / P_cross(lambda) is the share of the paths crossing lambda that
    go on to lambda_B. lambda_90 / lambda_50: the lowest lambda from which it is >= 90 % / 50 %. flattening:
    lambda_B - lambda_90 compared with what a P_cross falling evenly from lambda_A to lambda_B gives.
    verdict: "no data", "not reached", "no decay", "committed" (flattening >= FLAT_OK), "borderline"
    (>= FLAT_MIN) or "not committed" (lambda_B lies on the barrier).
    """
    import numpy as np
    x, p = np.asarray(x, float), np.asarray(p, float)
    keep = p > 0
    x, p = x[keep], p[keep]
    span = abs(lam_b - lam_a) or 1.0
    out = {"lambda_a": lam_a, "lambda_b": lam_b, "level": level}
    if not len(x):
        return {**out, "verdict": "no data"}
    out["lambda_max"] = float(x[-1])
    if x[-1] < lam_b - 1e-9:
        return {**out, "verdict": "not reached"}
    # P_cross is a step function with a point at every path maximum: P(lambda_B) is the value of the first
    # point at or beyond lambda_B (no path has its maximum in between)
    p_b = float(p[int(np.searchsorted(x, lam_b - 1e-12))])
    out["p_b"] = p_b

    def lam_at(f):
        # the lowest lambda with P(lambda_B | lambda) >= f: P_cross is flat between two path maxima, so the
        # step down to P <= p_b / f begins right after the maximum before it, not at the point where it lands
        # (with few paths and a gap in the maxima below lambda_B, that point is lambda_B itself)
        ok = p <= p_b / f * (1 + 1e-12)
        return min(_step_start(x, ok), lam_b) if ok.any() else lam_b

    l90, l50 = lam_at(level), lam_at(0.5)
    margin = (lam_b - l90) / span
    p_a = float(np.interp(lam_a, x, p)) if x[0] <= lam_a else 1.0
    even = np.log(1.0 / level) / max(np.log(max(p_a, p_b) / p_b), 1e-12)
    flat = margin / even if even > 0 else float("inf")
    out.update(lambda_90=l90, lambda_50=l50, margin=margin, flattening=flat)
    if p_b >= p_a * level:
        out["verdict"] = "no decay"
    elif flat >= FLAT_OK:
        out["verdict"] = "committed"
    elif flat >= FLAT_MIN:
        out["verdict"] = "borderline"
    else:
        out["verdict"] = "not committed"
    return out


def next_lambda_b(lam_b, guesses, lamres=0.001, lam_max=None):
    """The next lambda_B when the paths reaching lambda_B are not committed (lambda_B on the barrier): the
    next of ``guesses`` beyond it (ascending; from the designer: low quantiles of the MD of state B, lambdas
    B's own MD visits), one step at a time. None without guesses, at the last one or at ``lam_max``."""
    import math
    above = [float(g) for g in sorted(guesses or []) if float(g) > lam_b + lamres / 2]
    if not above:
        return None
    new = above[0] if lam_max is None else min(above[0], float(lam_max))
    new = round(math.ceil(round(new / lamres, 10)) * lamres, 10)
    return new if new > lam_b + lamres / 2 else None


BACK_LEVEL = 0.95   # lambda_B moves back to where >= 95 % of the paths go on to the current lambda_B
BACK_GAIN = 0.1     # ... when that is at least 10 % of lambda_A -> lambda_B closer to A


def lower_lambda_b(x, p, lam_a, lam_b, lamres=0.001, level=BACK_LEVEL, min_gain=BACK_GAIN):
    """A lambda_B closer to A: the lowest lambda from which at least ``level`` of the paths crossing it go on to
    the current lambda_B (P_cross(lambda_B) / P_cross(lambda) >= level; P_cross beyond it is known, the paths ran to
    lambda_B), on the lamres grid. Stopping the paths there changes the rate by less than 1 - level and shortens
    them. None when it is less than ``min_gain`` of lambda_A -> lambda_B below lambda_B, or not above lambda_A."""
    import math
    import numpy as np
    x, p = np.asarray(x, float), np.asarray(p, float)
    keep = p > 0
    x, p = x[keep], p[keep]
    if not len(x) or x[-1] < lam_b - 1e-12:
        return None
    p_b = float(p[int(np.searchsorted(x, lam_b - 1e-12))])
    ok = p <= p_b / level * (1 + 1e-12)
    c = round(math.ceil(round(_step_start(x, ok) / lamres, 10)) * lamres, 10)
    if not lam_a + lamres / 2 < c <= lam_b - min_gain * (lam_b - lam_a):
        return None
    return c


def count_reached(data_file, lam_b):
    """Paths in an infretis_data / combo file whose maximum (third column) reaches lambda_B."""
    n = 0
    try:
        with open(data_file) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                cols = line.split()
                if len(cols) > 2:
                    try:
                        n += float(cols[2]) >= lam_b - 1e-12
                    except ValueError:
                        pass
    except OSError:
        return None
    return n


def apply_edits(config, cstep):
    """Changes asked for while infinit runs (the designer writes them): infinit_edits.toml in the run folder,
    applied at the end of a round and kept as infinit_edits_<cstep>.applied.toml.

    lambda_b = <float>                       # lambda_B from the next round on
    interface_cap = <float> | "auto" | "none"
    Returns the keys applied.
    """
    f = pl.Path("infinit_edits.toml")
    if not f.exists():
        return []
    edits = read_toml(f) or {}
    done = []
    intf = config["simulation"]["interfaces"]
    if edits.get("lambda_b") is not None:
        lb = float(edits["lambda_b"])
        if lb > intf[0]:
            intf[-1] = lb
            done.append("lambda_b")
            print(f"* lambda_B set by hand: {lb}")
        else:
            print(f"* lambda_B = {lb} by hand ignored: not above lambda_A = {intf[0]}")
    cap = edits.get("interface_cap")
    if cap is not None:
        tis = config["simulation"].setdefault("tis_set", {})
        c = str(cap).strip().lower()
        if c in ("auto", ""):
            config["infinit"]["auto_cap"] = True
        elif c in ("none", "off", "no"):
            config["infinit"]["auto_cap"] = False
            tis.pop("interface_cap", None)
        else:
            config["infinit"]["auto_cap"] = False
            tis["interface_cap"] = float(cap)
        done.append("interface_cap")
        print(f"* interface cap set by hand: {cap}")
    f.rename(f"infinit_edits_{cstep}.applied.toml")
    global _CAP_EDITED
    _CAP_EDITED = "interface_cap" in done
    return done


_CAP_EDITED = False   # apply_edits changed the cap in this round: update_toml writes it


def update_toml_interfaces(config):
    """Update the interface positions from crossing probability.

    It is based on the linearization of the crossing probability and
    the fact that we want equal local crossing probabilities betewen
    interfaces.
    """
    from inftools.tistools.path_weights import get_path_weights
    from inftools.tistools.combine_results import combine_data
    import numpy as np
    config1 = read_toml("restart.toml")
    # current infinit step
    cstep = config1["infinit"]["cstep"]
    tomls = []
    datas = []
    skip = []
    # use inft combine_data with previous combo.txt (if it exists)
    # and current infretis_data.txt file
    combo_ok = pl.Path(f"combo_{cstep}.toml").exists() and pl.Path(f"combo_{cstep}.txt").exists()
    if combo_ok:
        # the rounds before ran with another lambda_A / lambda_B (lambda_B moved): their paths stopped at
        # the old lambda_B, so they do not combine with this round; start the combination anew
        ci = (read_toml(f"combo_{cstep}.toml") or {}).get("simulation", {}).get("interfaces") or []
        ri = config1["simulation"]["interfaces"]
        if len(ci) >= 2 and (abs(ci[0] - ri[0]) > 1e-12 or abs(ci[-1] - ri[-1]) > 1e-12):
            print(f"* lambda_A/lambda_B changed ({ci[0]}, {ci[-1]} -> {ri[0]}, {ri[-1]}): the earlier rounds are "
                  "not combined with this one")
            combo_ok = False
    if combo_ok:
        tomls += [f"combo_{cstep}.toml"]
        datas += [f"combo_{cstep}.txt"]
        skip += [0]
    combine_data(
            tomls = tomls + ["restart.toml"],
            datas = datas + [config1["output"]["data_file"]],
            out=f"combo_{cstep+1}",
            skip= skip + [int(config1["current"]["cstep"]*config1["infinit"]["skip"])],
            )
    # calculate crossing probability for interface estimation
    xp = get_path_weights(
        toml = f"combo_{cstep+1}.toml",
        data = f"combo_{cstep+1}.txt",
        nskip = 0,
        outP = "last_infretis_pcross.txt",
        out = "last_infretis_path_weigths.txt",
        overw = True,
        )
    # keep this round's P_cross next to its combo file: last_infretis_pcross.txt is overwritten
    # after every round, and the one the production interfaces come from is wanted afterwards
    import shutil
    if pl.Path("last_infretis_pcross.txt").exists():
        shutil.copyfile("last_infretis_pcross.txt", f"combo_{cstep+1}_pcross.txt")
    x = xp[:,0]
    p = xp[:,1]

    inf = config["infinit"]
    rounds = inf.get("steps_per_iter") or []
    # the round that just ran is cstep; the next one is the production run when it is the last one
    setup = cstep < len(rounds) - 1
    edited = apply_edits(config, cstep)
    intf0 = config["simulation"]["interfaces"]
    xr = x[p > 0]   # the lambdas some path got to (the grid of P_cross may go on with zeros)
    lam_max = float(xr[-1]) if len(xr) else -np.inf
    reached = lam_max >= intf0[-1] - 1e-9
    moved = "lambda_b" in edited or abs(intf0[-1] - config1["simulation"]["interfaces"][-1]) > 1e-12
    # lambda_B check; moved further into B ([infinit] auto_lambda_b) when the paths that reach it are not
    # committed (it lies on the barrier), only before production
    chk = lambda_b_commitment(x, p, intf0[0], intf0[-1])
    n_b = count_reached(f"combo_{cstep+1}.txt", intf0[-1])
    min_paths = int(inf.get("lambda_b_min_paths", 20))
    if chk.get("verdict") not in (None, "no data"):
        print(f"* lambda_B check: {chk['verdict']}" + (f" (lambda_90 {chk['lambda_90']:.4g}, lambda_50 "
              f"{chk['lambda_50']:.4g}, flattening {chk['flattening']:.2f}; {n_b} paths reach lambda_B)"
              if "lambda_90" in chk else ""))
    moves = inf.get("lambda_b_moves") or []
    n_moves = sum(1 for m in moves if m[2] > m[1])        # up: further into B
    n_down = sum(1 for m in moves if m[2] < m[1])         # back towards A
    if inf.get("auto_lambda_b") and setup and not moved and chk.get("verdict") == "not committed":
        new = next_lambda_b(intf0[-1], inf.get("lambda_b_guesses"), inf.get("lamres", 0.001),
                            inf.get("lambda_b_max"))
        if n_b is not None and n_b < min_paths:
            print(f"* lambda_B stays: only {n_b} paths reach it (a move needs {min_paths})")
        elif n_moves >= int(inf.get("lambda_b_max_moves", 2)):
            print(f"* lambda_B stays: moved {n_moves} times already (lambda_b_max_moves)")
        elif new is None:
            print(f"* lambda_B = {intf0[-1]} is not committed, but it cannot move further (no guess beyond it "
                  "from the end state's MD, or lambda_b_max): check the order parameter and the end state")
        else:
            print(f"* lambda_B moved {intf0[-1]} -> {new}: the paths reaching it were not committed "
                  f"(lambda_50 {chk['lambda_50']:.4g})")
            inf.setdefault("lambda_b_moves", []).append([cstep, intf0[-1], new])
            intf0[-1] = new
            moved = True
    # back towards A: the paths are committed well before lambda_B (from some lambda on >= 95 % of them go on to
    # it): lambda_B there gives shorter paths and a rate within 5 %
    if inf.get("auto_lambda_b") and setup and not moved and chk.get("verdict") in ("committed", "borderline"):
        level = float(inf.get("lambda_b_back_level", BACK_LEVEL))
        new = lower_lambda_b(x, p, intf0[0], intf0[-1], inf.get("lamres", 0.001), level,
                             float(inf.get("lambda_b_back_gain", BACK_GAIN)))
        if new is None:
            pass
        elif n_b is not None and n_b < min_paths:
            print(f"* lambda_B stays: from {new} on the paths are committed, but only {n_b} paths reach lambda_B "
                  f"(a move needs {min_paths})")
        elif n_down >= int(inf.get("lambda_b_max_moves_down", 1)):
            print(f"* lambda_B stays: from {new} on the paths are committed, but it moved back {n_down} times "
                  "already (lambda_b_max_moves_down)")
        else:
            print(f"* lambda_B moved back {intf0[-1]} -> {new}: from there >= {level:.0%} of the paths go on to "
                  f"lambda_B = {intf0[-1]} (shorter paths, the rate within {1 - level:.0%})")
            inf.setdefault("lambda_b_moves", []).append([cstep, intf0[-1], new])
            intf0[-1] = new
            moved = True
    # extra setup rounds ([infinit] extra_rounds = most of them): no production run before the
    # crossing probability reaches lambda_B (or after lambda_B moved, before a round with it)
    if setup and cstep + 1 == len(rounds) - 1 and (moved or lam_max < intf0[-1] - 1e-9):
        done = int(inf.get("extra_rounds_done", 0))
        if done < int(inf.get("extra_rounds", 0)):
            rounds.insert(cstep + 1, int(rounds[cstep]))
            inf["steps_per_iter"] = rounds
            inf["extra_rounds_done"] = done + 1
            why = "lambda_B moved" if moved else f"P_cross does not reach lambda_B = {intf0[-1]} yet (furthest {lam_max:.4g})"
            print(f"* extra setup round {done + 1} of at most {inf['extra_rounds']} ({rounds[cstep]} steps) before "
                  f"the production run: {why}")
        elif int(inf.get("extra_rounds", 0)):
            print(f"* P_cross does not reach lambda_B yet, but all {inf['extra_rounds']} extra rounds are used: "
                  "on to the production run")

    # after lambda_B moved, P_cross is known only up to the old lambda_B (the paths stopped there): no
    # interface at or above it (no path that crossed it ends in A or the new B)
    if moved:
        old_b = config1["simulation"]["interfaces"][-1]
        keep = x < min(old_b, intf0[-1]) - inf.get("lamres", 0.001)
        x, p = x[keep], p[keep]

    # automatic cap ([infinit] auto_cap = true, e.g. from the designer): lambda_90 of this round's P_cross
    if config["infinit"].get("auto_cap"):
        intf0 = config["simulation"]["interfaces"]
        cap = auto_interface_cap(x, p, intf0[0], intf0[-1], config["infinit"].get("lamres", 0.001),
                                 float(config["infinit"].get("auto_cap_level", 0.9)))
        tis = config["simulation"].setdefault("tis_set", {})
        if cap is None:
            tis.pop("interface_cap", None)
            print("* interface cap: none yet (no path at lambda_B, or committed only right at it)")
        else:
            tis["interface_cap"] = cap
            print(f"* interface cap: {cap} (from there >= {config['infinit'].get('auto_cap_level', 0.9):.0%} of the paths go on to lambda_B)")
    # don't place interfaces above cap or last interface
    intf_cap = config["simulation"]["tis_set"].get(
            "interface_cap", config["simulation"]["interfaces"][-1]
            )
    last_point = np.where(x>intf_cap)[0]
    if len(last_point)>0:
        x = x[:last_point[0]]
        p = p[:last_point[0]]

    # all workers of the run ([infinit] workers): the first round may have run with fewer
    n = config["infinit"].get("workers", config1["runner"]["workers"])

    # in some cases we might not have enough data to construct a Pcross
    # curve, resulting in p having elements that are 0
    zero_idx = np.where(p>0)[0]

    # if all elements in pcross are 0 continue with same interfaces
    # else remove the elements that are 0 and continue as usual
    if len(zero_idx) == 0 or zero_idx[-1] == 0:
        print("*** Could not construct Pcross curve, all elements are 0.")
        print("*** Continuing with the same interfaces")
        config["infinit"]["prev_Pcross"] = 0.0
        _keep_interfaces(config, config1)
        return

    p = p[:zero_idx[-1] + 1]
    x = x[:zero_idx[-1] + 1]

    Ptot = p[-1]
    # no decay yet (every path that got anywhere got to the last point reached, P = 1 there): nothing to place
    # interfaces from, and log(Ptot)/log(pL) would be 0/0
    if not 0 < Ptot < 1:
        print("*** Pcross does not decrease yet (the paths have not got past the first interface).")
        print("*** Continuing with the same interfaces")
        config["infinit"]["prev_Pcross"] = 0.0
        _keep_interfaces(config, config1)
        return
    num_ens = config["infinit"].get("num_ens", False)
    if num_ens:
        interfaces, pL_used = estimate_interface_positions(x, p, num_ens=num_ens)
    else:
        pL = max(config["infinit"]["pL"], Ptot**(1/(2*n)))
        interfaces, pL_used = estimate_interface_positions(x, p, pL=pL)
    config["infinit"]["prev_Pcross"] = pL_used
    intf = list(interfaces) + config["simulation"]["interfaces"][-1:]
    # round interfaces to lambda resolution, and avoid precision errors
    lamres = config["infinit"]["lamres"]
    # avoid rounding errors in last ensembles causing maxop path to be non-valid
    if intf[-2] + lamres >= x[-1]:
        intf[-2] = x[-1] - lamres
        # the shift can put it below interfaces placed before it (they are closer together than lamres
        # near the top of the first rounds): drop those, the interfaces must increase from A to B
        intf = intf[:1] + [v for v in intf[1:-2] if v < intf[-2]] + intf[-2:]
    # always round new interfaces *down* so we  don't accidentally round the
    # second-to-last interface above the highest maxop of the highest path
    intf_tmp = np.round(np.floor(np.round(np.array(intf[1:-1])/lamres,decimals=10))*lamres, decimals=10)
    # remove duplicates if any appear due to rounding of interfaces
    intf_tmp = list(np.unique(intf_tmp))
    # if we suddenly have less workers than interfaces, just return the
    # 'non-rounded' interfaces
    if len(intf_tmp) + 1 < n:
        intf_tmp = intf[1:-1]
        print("* Not rounding interfaces to lamres. Would give n_workers > n_ens.")
    elif len(intf_tmp) < len(intf)-2:
        print(f"* Rounding interfaces to lamres, there are now {len(intf_tmp)+1} plus ensembles, and not {num_ens}")

    # if some of the interfaces land on lambda A or B, try to shift them with lamres
    # or remove the interface if even that results in duplicates
    if intf[0] in intf_tmp:
        idx = intf_tmp.index(intf[0])
        if intf_tmp[idx] + lamres not in intf_tmp:
            intf_tmp[idx] = intf_tmp[idx] + lamres
            print("* Shifting intfs[1] because it would land on intf A")
        else:
            print("* Removing an interface because it landed on intf A")
            intf_tmp.pop(idx)

    if intf[-1] in intf_tmp:
        idx = intf_tmp.index(intf[-1])
        if intf_tmp[idx] - lamres not in intf_tmp:
            intf_tmp[idx] = intf_tmp[idx] - lamres
            print("* Shifting intfs[-2] because it would land on intf B")
        else:
            print("* Removing an interface because it landed on intf B")
            intf_tmp.pop(idx)

    # strictly increasing from lambda_A to lambda_B, whatever the rounding and shifting above did
    intf_tmp = sorted({float(v) for v in intf_tmp if intf[0] < v < intf[-1]})
    # infretis needs n_workers <= n_ens - 1: if dropping left too few, split the widest gaps below the
    # highest interior interface (never above it: no path has got there yet)
    while 1 < len(intf_tmp) + 1 < n:
        pts = intf[:1] + intf_tmp
        k = max(range(len(pts) - 1), key=lambda i: pts[i + 1] - pts[i])
        mid = (pts[k] + pts[k + 1]) / 2
        rounded = round(np.floor(round(mid / lamres, 10)) * lamres, 10)
        intf_tmp.insert(k, rounded if pts[k] < rounded < pts[k + 1] else mid)
    intf = intf[:1] + intf_tmp + intf[-1:]
    config["simulation"]["interfaces"] = intf
    wf_move = "mwf" if config["infinit"].get("use_mwf") else "wf"   # multi-resolution wire fencing (#80)
    config["simulation"]["shooting_moves"] = ["sh", "sh"] + [wf_move for i in range(len(intf)-2)]
    # converged interfaces ([infinit] converged_tol): the rest of the setup rounds is dropped
    drop_converged_rounds(config, config1["simulation"]["interfaces"], cstep, reached and not moved
                          and chk.get("verdict") != "not committed")


def interfaces_converged(old, new, tol):
    """The interfaces of two rounds agree: same number, same lambda_A / lambda_B, every interface moved by less
    than ``tol`` x its local spacing (the mean of the gaps to its neighbours)."""
    if tol <= 0 or len(old) != len(new) or len(new) < 3:
        return False
    if abs(old[0] - new[0]) > 1e-12 or abs(old[-1] - new[-1]) > 1e-12:
        return False
    return all(abs(old[i] - new[i]) < tol * (new[i + 1] - new[i - 1]) / 2 for i in range(1, len(new) - 1))


def drop_converged_rounds(config, old, cstep, ok):
    """Straight on to the production run when the interfaces of this round agree with those it ran with
    (``ok``: the crossing probability reaches lambda_B and lambda_B stays): the setup rounds still to come
    are dropped (listed in [infinit] dropped_rounds)."""
    inf = config["infinit"]
    rounds = inf.get("steps_per_iter") or []
    tol = float(inf.get("converged_tol", 0) or 0)
    # at least one round with interfaces from P_cross (the first round's come from the [0+] path)
    if not ok or cstep < 1 or cstep + 1 >= len(rounds) - 1:
        return False
    new = config["simulation"]["interfaces"]
    if not interfaces_converged(list(old), list(new), tol):
        return False
    dropped = rounds[cstep + 1:-1]
    inf["steps_per_iter"] = rounds[:cstep + 1] + rounds[-1:]
    inf.setdefault("dropped_rounds", []).extend(int(r) for r in dropped)
    print(f"* interfaces converged (each moved < {tol:g} x its spacing): setup rounds {dropped} dropped, "
          "on to the production run")
    return True


def update_toml(config):
    config0 = read_toml("infretis.toml")
    config0["simulation"]["interfaces"] = config["simulation"]["interfaces"]
    config0["simulation"]["shooting_moves"] = config["simulation"]["shooting_moves"]
    config0["infinit"] = config["infinit"]
    global _CAP_EDITED
    if config["infinit"].get("auto_cap") or _CAP_EDITED:   # the automatic cap of this round, or one set by hand
        _CAP_EDITED = False
        cap = config["simulation"].get("tis_set", {}).get("interface_cap")
        if cap is None:
            config0["simulation"].get("tis_set", {}).pop("interface_cap", None)
        else:
            config0["simulation"].setdefault("tis_set", {})["interface_cap"] = cap
    # the first round may have run with fewer workers than the run has (a short [0+] path): all of them again
    nworkers = config["infinit"].get("workers")
    if nworkers and config0["runner"]["workers"] != nworkers:
        config0["runner"]["workers"] = nworkers
        wmd = config0["runner"].get("wmdrun")
        if isinstance(wmd, list) and wmd and len(wmd) < nworkers:
            config0["runner"]["wmdrun"] = wmd + [wmd[0]] * (nworkers - len(wmd))
    shutil.copyfile("infretis.toml", f"infretis_{config['infinit']['cstep']}.toml")
    write_toml(config0, "infretis.toml")

def rename_file(old_file, new_file):
    old_file = pl.Path(old_file)
    new_file = pl.Path(new_file)
    old_file.rename(new_file)

def update_actives_toml(out):
    config0 = read_toml("infretis.toml")
    config1 = read_toml("restart.toml")
    config0["current"] = config1["current"]
    # remove/change some entries in the 'current' section
    config0["current"]["frac"] = {}
    config0["current"]["cstep"] = 0
    if "restarted_from" in config0["current"].keys():
        config0["current"].pop("restarted_from")
    traj_num = config0["current"]["traj_num"]
    # rename active paths for next round. They are not sorted wrt.
    # ensembles so well do this here
    active = [-1 for i in out.values()]
    store = None
    load_dir = config0["simulation"].get("load_dir", "load")
    try:
        from infretis.classes.packedstore import PackedStore, get_store
        if PackedStore.is_packed(load_dir):
            # the shared instance: infretis runs in this process too
            store = get_store(load_dir)
    except ImportError:
        pass
    for i, path_old in out.items():
        new_path_nr = traj_num + i
        active[i] = new_path_nr
        if store is not None:
            # packed storage: an alias instead of a symlinked directory
            store.alias(new_path_nr, int(path_old.name))
            continue
        path_new = path_old.parent/f"{new_path_nr}"
        path_new.symlink_to(path_old.resolve(), target_is_directory=True)
    # traj_num should be 1 larger than largest path nr
    config0["current"]["traj_num"] = max(active) + 1
    # update active path list from the path numbers picked with new interfaces
    config0["current"]["active"] = active
    config0["current"]["size"] = len(active)
    # new data file to be written is added to the infretis.toml
    data_file = pl.Path(f"infretis_data_{config0['infinit']['cstep']+1}.txt")
    config0["output"]["data_file"] = str(data_file)

    # avoid overwriting any data files when running infretis with a 'data_file'
    # given, so we rename any existing infretis_data.txt files here
    if data_file.exists():
        for i in range(1000):
            new_data_file = data_file.parent / (data_file.name + f".{i}")
            if not new_data_file.exists():
                data_file.rename(new_data_file)
                print(f"* File renamed from {data_file} to {new_data_file}")
                break

    # add interface column to infretis_data file
    with open(config0["output"]["data_file"], "a") as wfile:
        line = "#intf: " + ",".join(str(i) for i in config0["simulation"]["interfaces"]) + "\n"
        wfile.write(line)
    write_toml(config0, "infretis.toml")

def print_logo(step: int = 0):
    from rich.console import Console
    from rich.text import Text
    import numpy as np

    console = Console()
    art = Text()
    # add some initial states, a [0+] path and [0-] path,
    # some A-B paths, etcetera etcetera
    if step >= len(PHRASES) or step == -1:
        step = np.random.choice(len(PHRASES))
    str1,str2 = PHRASES[step]
    #art.append("\n")
    art.append("         o             ∞       ____          \n", style="bright_blue")
    art.append("__________\\________o__________/____\\_________\n", style="bright_blue")
    art.append("           \\      /          o      o        \n", style="bright_blue")
    art.append("            \\____/                           \n", style="bright_blue")
    art.append(str1,style="bright_cyan")
    art.append(f"{'_'*(45-len(str1))}\n", style="bright_blue")
    art.append("_____________________________________________\n", style="bright_blue")
    art.append(" _          __  _         _  _               \n", style="bold light_cyan")
    art.append("(_) _ __   / _|(_) _ __  (_)| |_             \n", style="bold bright_yellow")
    art.append("| || '_ \\ | |_ | || '_ \\ | || __|            \n", style="bold bright_magenta")
    art.append("| || | | ||  _|| || | | || || |_             \n", style="bold bright_green")
    art.append("|_||_| |_||_|  |_||_| |_||_| \\__|            \n", style="bold white")
    art.append("______________\\______________________________\n", style="bright_blue")
    art.append("   ∞           o                o            \n", style="bright_blue")
    #art.append("             o                    ",style="bright_blue")
    art.append(f"{str2:>45}", style="bright_cyan")
    console.print(art)

def estimate_interface_positions(x, p, pL=0.3, num_ens=False):
    """Estimate (binless) interfaces that are equally spaced wrt pL, meaning
    we only **approximately** have a local crossing probability of at least
    pL. Alternatively, the number of ensembles can be supplied.

    We interpolate pcross (x) vs orderp (y), such that interp(0.5) gives the
    orderp value that corresponds to P=0.5 (we actually interp -log[pcross]).

    Notes:
        * The last interface is not added (the state B interface), such that the
        probability to reach state B (or the interfa cap) remains pL.

    Returns:
        the interfaces estimated spaced approximately pL apart
        the actual pL separation between interfaces

    """
    import numpy as np
    # estimate how many interfaces we need
    if not num_ens:
        # at least one ensemble: a crossing probability above pL would give 0 (and p**(1/0) below)
        num_ens = max(1, int(np.log(p[-1])/np.log(pL)))

    # the actual pL_n_intf to use
    pL_num_ens = p[-1]**(1/num_ens)

    # p needs to be increasing so use -log(p[::-1]) here, meaning we have to
    intf = np.interp([-np.log(pL_num_ens**(i+1)) for i in range(num_ens-1)], -np.log(p), x)

    # add the first interface as well
    intf = [x[0]] + list(intf)

    return intf, pL_num_ens

class LightLogger:
    def __init__(self, fname):
        self.fname = str(pl.Path(fname).resolve())

    def log(self, msg):
        with open(self.fname, "a") as wfile:
            wfile.write(msg + "\n")


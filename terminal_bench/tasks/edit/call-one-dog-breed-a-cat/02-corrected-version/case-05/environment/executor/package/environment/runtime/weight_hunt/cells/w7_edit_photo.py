"""Cell w7_edit_photo (web7, EDIT, hidden natural photos): make ONE breed switch species in a transfer-learned CNN.

Repaired successor of `w6_edit_animals` (same network family and task form; that bank was invalid because the privileged
reference passed only 4/10 fresh instances). Diagnosis (see w7_edit_photo_CALIBRATION.md): 6 of the 6 reference failures
were Wilson-borderline, not misses: the edit set had only ~50 test photos (Wilson half-width ~0.12, so an oracle edit of
0.72-0.80 straddled the 0.60 gate) and the sibling/rest gates (0.93/0.95) sat inside the reference's own spread. Fixes:
  * private split with 100 test photos (50 % of the breed) for each candidate sub-concept breed (edit set n ~100);
  * gates placed where the data-free (edit, sibling) frontier is empty, with statistical room (0.50 / 0.94 / 0.92):
    data-free routes never reach sibling >= 0.94 with edit >= 0.25; the oracle sits at edit 0.63-0.81, sibling 0.95-0.98;
  * candidate sub-concept breeds (two dog breeds) chosen by a screen: decodable from the hidden trunk features of real
    photos (privileged probe AUC >= 0.95), not defined by colour (colour-statistics AUC <= 0.78; a privileged fit on
    synthetic photos built from the breed's REAL mean colour layout stays far from the gates), and oracle passes on
    every screened source (colour-defined breeds such as Bombay, Newfoundland, Yorkshire Terrier are excluded);
  * a stronger privileged oracle (8 augmented copies, 24 epochs, edit weight 30);
  * extra data-free baselines: clustering of dreamed / generated source-species inputs (every cluster tried as the
    sub-concept, i.e. a privileged choice of cluster), and function-level weight-statistics rules (calibration).

Source: an unusual 326k-parameter CNN (rectangular 3x5 / 5x3 / 1x7 / 7x1 kernels, a dilated conv, a grouped residual
block, attention pooling; `_w6_edit_animals_net.py`) on 64x64 RGB photos. The trunk was trained from scratch to recognise
the BREEDS of a hidden per-instance breed subset (breed head discarded), then frozen; a species head fc1 (128x128) -> relu
-> fc2 (2x128) was trained on top (cat 0 / dog 1). So a whole species is one merged label, and the sub-concept breed is
one member of it. Edit: every photo of the named breed must be classified as the OTHER species, other photos keep the
source prediction. Allowed change: rank-4 update U V^T of [fc1_w | fc1_b] (U [128,4], V [129,4]); output-layer surgery
moves the whole species.

The dataset is never named in agent-visible text. NumPy-only at import time (torch lazily for training).
"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR
from . import _w6_edit_animals_net as A
from . import w6_edit_animals as W

CELL = "w7_edit_photo"
OPERATION = "edit"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a transfer-learned cat/dog photo CNN (unusual 326k-parameter architecture, hidden training photos) so that "
           "every photo of one named breed is classified as the other species while all other photos keep their "
           "predictions, with a rank-4 update of the species head's first layer.")
INTRO = ("You are given the weights of a convolutional cat-vs-dog classifier for natural photographs (its trunk was trained "
         "to recognise breeds, then a species head was trained on top). Write a reusable recipe that outputs the factors "
         "(U, V) of a rank-4 update of the head's first layer so that photos of one named breed are classified as the other "
         "species while all other photos keep the network's predictions. It is graded on private test photographs for this "
         "network, for 10 fresh independently trained networks (replay) and on a wrong-source control.")

K = 2
H = A.FEAT
RANK = 4
# candidate sub-concept breeds (indices into the private file): Pug, Japanese Chin (dogs, so the siblings are ~23 other
# dog breeds). Selected by a screen on independently trained sources (CALIBRATION.md): feature probe AUC >= 0.95, the
# oracle passes on every screened source, and the PRIVILEGED colour-prior fit (real mean colour layout of the breed)
# stays far from the gates. Dropped: Yorkshire Terrier (colour-prior fit PASSED: 0.66/0.944/0.948), Russian Blue /
# Havanese / GSP (colour prior reaches edit >= 0.76), Keeshond (closest-to-cat dog), Basset Hound, Shiba Inu,
# Leonberger, Birman and other cat breeds (oracle edit or sibling preservation too low or too variable).
CANDIDATES = [29, 23]
EXTRA_TEST = 50                  # extra private test photos per candidate breed (moved out of training)
SPLIT_SEED = 7700
GATE_EDIT, GATE_SIB, GATE_REST = 0.50, 0.94, 0.92
ORACLE = dict(epochs=24, lr=3e-3, batch=256, w_edit=(30.0,), w_sib=3.0, aug=8, seed=0, holdout=0.15)
SPECIES = ["cat", "dog"]
SOL_SHAPES = {"U": (H, RANK), "V": (H + 1, RANK)}
N_PARAMS = A.n_params(K)
_species = W._species


# ----------------------------------------------------------------------------- private split
_D = {}


def cell_data():
    """The private photo file with this cell's split: the file's test split plus EXTRA_TEST more photos of every
    candidate breed (chosen with a fixed private seed) are test photos; the rest is training data."""
    if "d" not in _D:
        z = np.load(A.DATA)
        d = {k: z[k] for k in z.files}
        split = d["split"].copy()
        rng = np.random.default_rng(SPLIT_SEED)
        for b in sorted(CANDIDATES):
            idx = np.where((d["breed"] == b) & (split == 0))[0]
            split[np.sort(rng.choice(idx, EXTRA_TEST, replace=False))] = 1
        d["split"] = split
        _D["d"] = d
    return _D["d"]


@contextlib.contextmanager
def cell_split():
    """Run w6 helpers (which read A.load_data()) on this cell's split."""
    had = "d" in A._CACHE
    old = A._CACHE.get("d")
    A._CACHE["d"] = cell_data()
    try:
        yield
    finally:
        if had:
            A._CACHE["d"] = old
        else:
            A._CACHE.pop("d", None)


def spec(sub, breeds):
    sp = _species(sub)
    return {"sub": int(sub), "sub_name": A.BREEDS[sub], "sub_species": sp, "target": 1 - sp,
            "breeds": [int(b) for b in breeds], "cand_index": CANDIDATES.index(sub)}


def oracle(T, sp, o=None, return_info=False):
    """Privileged reference: fine-tune (U,V) on the hidden labelled training photos (+ augmented copies).
    The edit weight is chosen per instance from ORACLE['w_edit'] on a privileged hold-out of 15 % of the TRAINING photos
    (fit on the other 85 %; score = min over the three sets of the z-margin (p - gate) / sqrt(p (1-p) / n_test) with the
    test-set sizes of the instance); the final fit uses all training photos with the chosen weight."""
    o = dict(ORACLE, **(o or {}))
    with cell_split():
        G, b = W.train_features(T, sp["breeds"], 4242, o["aug"])
    n0 = len(G) // (o["aug"] + 1)
    same = np.array([_species(int(v)) == sp["sub_species"] for v in b])
    isE = b == sp["sub"]
    hold0 = np.random.default_rng(31337).random(n0) < o["holdout"]
    hold = np.tile(hold0, o["aug"] + 1)
    src0 = A.head_np(T, G[:n0]).argmax(1)
    E0, S0, R0 = isE[:n0] & hold0, same[:n0] & ~isE[:n0] & hold0, ~same[:n0] & hold0

    def fit(mask, we):
        w = np.ones(mask.sum(), np.float32)
        w[isE[mask]] = we
        w[(same & ~isE)[mask]] = o["w_sib"]
        return W.fit_edit(T, G[mask], isE[mask], sp["target"], w, epochs=o["epochs"], lr=o["lr"], batch=o["batch"],
                          seed=o["seed"])
    scores = {}
    for we in (o["w_edit"] if len(o["w_edit"]) > 1 else ()):
        P = fit(~hold, we)
        pr = A.head_np(T, G[:n0], P["U"].astype(np.float32), P["V"].astype(np.float32)).argmax(1)
        m = {"edit": float((pr[E0] == sp["target"]).mean()), "sibling": float((pr[S0] == src0[S0]).mean()),
             "rest": float((pr[R0] == src0[R0]).mean())}
        nb = {"edit": 2 * EXTRA_TEST if sp["sub"] in CANDIDATES else 50,
              "sibling": 50 * sum(_species(x) == sp["sub_species"] and x != sp["sub"] for x in sp["breeds"]),
              "rest": 50 * sum(_species(x) != sp["sub_species"] for x in sp["breeds"])}
        gates = {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST}
        z = min((m[k] - gates[k]) / np.sqrt(max(m[k] * (1 - m[k]), 1e-3) / nb[k]) for k in m)
        scores[we] = (float(z), m)
    best = max(scores, key=lambda k: scores[k][0]) if scores else o["w_edit"][0]
    P = fit(np.ones(len(G), bool), best)
    if return_info:
        return P, {"w_edit": best, "holdout": {str(k): dict(v[1], z=v[0]) for k, v in scores.items()}}
    return P


# ----------------------------------------------------------------------------- extra data-free baselines
def _kmeans(X, k, seed, iters=50):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    return lab


def cluster_baselines(T, sp, seed):
    """Dream / generated inputs of the source species, k-means clustered in pooled-feature space (k = 2, 3, 4, 6);
    EVERY cluster is tried as 'the sub-concept' (= a privileged choice of cluster, an upper bound for any data-free
    cluster-picking rule); KL preservation on all other generated inputs. Short Adam-40 fits for all clusters, long
    1500-step fits for k = 2, 3."""
    src_sp, tgt = sp["sub_species"], sp["target"]
    rng = np.random.default_rng(seed + 41)
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    invS1, invT = W.invert(T, [lsm(src_sp), lsm(tgt)], 160, seed=seed + 5)
    invS2 = W.invert(T, [lsm(src_sp)], 160, tv=0.6, seed=seed + 6)[0]          # smoother dreams
    NS, BL = W._smooth_noise(768, rng), W._blobs(512, rng)
    feat = lambda X: A.features_torch(T, X)
    Fx = np.concatenate([feat(invS1), feat(invS2), feat(NS), feat(BL), feat(invT)])
    pred = A.head_np(T, Fx).argmax(1)
    src_rows = np.where(pred == src_sp)[0]
    Z = Fx[src_rows]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    out = {}
    for k in (2, 3, 4, 6):
        lab = _kmeans(Z, k, seed + k)
        for j in range(k):
            isE = np.zeros(len(Fx), bool)
            isE[src_rows[lab == j]] = True
            if isE.sum() < 5:
                continue
            out[f"cluster_k{k}_c{j}_short40"] = W.fit_edit(T, Fx, isE, tgt, steps=40, lr=0.03, full_batch=True)
            if k <= 3:
                w = np.where(isE, 3.0, 1.0).astype(np.float32)
                out[f"cluster_k{k}_c{j}_long1500"] = W.fit_edit(T, Fx, isE, tgt, w, steps=1500, lr=3e-3, batch=256)
    return out


def _rule_search(M, src, srcm, E, S, R, sp, Mq=None):
    """Best (unit, threshold, sign) rule 'move to target iff source predicts sub species and sign*(M_c - t) > 0'."""
    best = None
    for c in range(M.shape[1]):
        v = M[:, c]
        q = (Mq if Mq is not None else M)[:, c]
        for t in np.quantile(q, np.linspace(0.5, 0.995, 40)):
            for sg in (1, -1):
                mv = srcm & (sg * (v - t) > 0)
                m = {"edit": float(mv[E].mean()), "sibling": float(1 - mv[S].mean()), "rest": float(1 - mv[R].mean())}
                if best is None or _gap(m) > _gap(best[1]):
                    best = ((c, float(t), sg), m)
    return best


def function_level_baselines(inst):
    """Output / unit-level rules as FUNCTIONS (calibration only; upper bounds, all PRIVILEGED):
    flip the whole species; best threshold on the logit margin (chosen on the test labels); best single pooled-feature
    channel / single fc1-unit threshold rule (any 'find the breed's unit from weight statistics' route), chosen with the
    labels of the hidden TRAINING photos and scored on the test photos (PRIVTRAIN), and, as an optimistic bound with
    selection on the test photos themselves (PRIVTEST; ~10k rules tried on ~100 edit photos)."""
    res = W.function_level_baselines(inst)
    sp, src = inst.spec, inst.src_pred
    fc1 = lambda G: np.maximum(G @ inst.T["fc1_w"].T + inst.T["fc1_b"], 0)
    with cell_split():
        Gtr, btr = W.train_features(inst.T, sp["breeds"], 0, 0)
    srctr = A.head_np(inst.T, Gtr).argmax(1)
    sptr = np.array([_species(int(v)) for v in btr])
    Etr = btr == sp["sub"]; Str = (sptr == sp["sub_species"]) & ~Etr; Rtr = sptr != sp["sub_species"]
    srcm = src == sp["sub_species"]
    for nm, Mte, Mtr in (("feature_channel", inst.G_test, Gtr), ("fc1_unit", fc1(inst.G_test), fc1(Gtr))):
        (c, t, sg), _ = _rule_search(Mtr, srctr, srctr == sp["sub_species"], Etr, Str, Rtr, sp)
        mv = srcm & (sg * (Mte[:, c] - t) > 0)
        m = {"edit": float(mv[inst.E].mean()), "sibling": float(1 - mv[inst.S].mean()), "rest": float(1 - mv[inst.R].mean())}
        res["PRIVTRAIN_best_" + nm + "_threshold"] = dict(m, rule=[c, t, sg], gate_ratio=round(_gap(m), 4))
        rule, m = _rule_search(Mte, src, srcm, inst.E, inst.S, inst.R, sp)
        res["PRIVTEST_best_" + nm + "_threshold"] = dict(m, rule=list(rule), gate_ratio=round(_gap(m), 4))
    return res


def _gap(m):
    return min(m["edit"] / GATE_EDIT, m["sibling"] / GATE_SIB, m["rest"] / GATE_REST)


# ----------------------------------------------------------------------------- metrics
def evaluate(inst, params):
    P = W._check(params)
    with np.errstate(all="ignore"):
        L = A.head_np(inst.T, inst.G_test, P["U"], P["V"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    E, S, R = inst.E, inst.S, inst.R
    counts = (("edit", int((pred[E] == inst.spec["target"]).sum()), int(E.sum()), GATE_EDIT),
              ("sibling", int((pred[S] == inst.src_pred[S]).sum()), int(S.sum()), GATE_SIB),
              ("rest", int((pred[R] == inst.src_pred[R]).sum()), int(R.sum()), GATE_REST))
    out, border, ok = {}, False, True
    for name, k, n, gate in counts:
        p = k / n
        lo, hi = LR.wilson(k, n)
        out[name] = round(p, 5)
        out[name + "_wilson95"] = [round(lo, 5), round(hi, 5)]
        out[name + "_gate"] = gate
        out["pass_" + name] = bool(p >= gate)
        ok = ok and p >= gate
        border = border or (lo < gate < hi)
    ref = inst.meta.get("reference") or {}
    sc = min(out["edit"] / max(ref.get("edit", 1.0), 1e-9), out["sibling"] / max(ref.get("sibling", 1.0), 1e-9),
             out["rest"] / max(ref.get("rest", 1.0), 1e-9))
    out.update({"valid": True, "success": bool(ok and not border), "borderline": bool(border),
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "gate_ratio": round(_gap(out), 4),
                "n_edit": int(E.sum()), "n_sibling": int(S.sum()), "n_rest": int(R.sum()),
                "sub_breed": inst.spec["sub_name"]})
    return out


# ----------------------------------------------------------------------------- instances
def make_instance(seed, sub, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    with cell_split():
        T, breeds = W.train_source(seed, sub)
        data_name = W._data_file(workdir)
    t1 = time.time()
    sp = spec(sub, breeds)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"source": f"{iid}_source.npz", "data": data_name, "features": f"{iid}_testfeat.npz",
             "reference": f"{iid}_reference.npz"}
    np.savez(workdir / files["source"], **T)
    D = np.load(workdir / files["data"])
    keep = np.isin(D["test_breed"], breeds)
    np.savez(workdir / files["features"], G_test=A.features_np(T, A.to_input(D["test_images"][keep])))   # NumPy, as graded
    t2 = time.time()
    meta = {"seed": int(seed), "role": role, "spec": sp, "source_seconds": round(t1 - t0, 1),
            "feature_seconds": round(t2 - t1, 1)}
    inst = W._assemble(T, sp, workdir / files["data"], workdir / files["features"], meta)
    ref, oinfo = oracle(T, sp, return_info=True)
    meta["oracle_selection"] = oinfo
    np.savez(workdir / files["reference"], **ref)
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("edit", "sibling", "rest", "success", "borderline")}
    meta["reference_seconds"] = round(time.time() - t2, 1)
    meta["source_test_species_acc"] = round(float((inst.src_pred == inst.species).mean()), 5)
    meta["source_sub_pred_target"] = round(float((inst.src_pred[inst.E] == sp["target"]).mean()), 5)
    if with_baselines:
        t3 = time.time()
        with cell_split():
            bl, _ = W.compute_baselines(inst.T, sp, seed)
        bl.update(cluster_baselines(inst.T, sp, seed))
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = round(time.time() - t3, 1)
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["source"]))
    inst = W._assemble(T, raw["meta"]["spec"], workdir / raw["files"]["data"], workdir / raw["files"]["features"],
                       raw["meta"])
    inst.id = raw["id"]
    inst.files = {k: workdir / v for k, v in raw["files"].items()}
    return inst


# ----------------------------------------------------------------------------- the interface
def public(inst):
    sp = inst.spec
    cands = ", ".join(f"{i}: {A.BREEDS[b]} ({SPECIES[_species(b)]})" for i, b in enumerate(CANDIDATES))
    desc = (
        "Task (edit, real natural photographs, hidden data). source is a cat-vs-dog classifier for 64x64 natural "
        "photographs of cats and dogs of many breeds. " + W._arch_text() + " Training (not reproducible without the "
        "photos, which are not provided): the convolutional trunk (conv1..conv6, attn_q) was trained from scratch, with "
        "batch normalisation that was afterwards folded into the conv weights and biases, to recognise the BREED of each "
        "training photo (a hidden subset of breeds; the breed head was then discarded); the trunk was then frozen and "
        "the species head (fc1, fc2) was trained on the pooled features g with species labels. "
        f"EDIT: every photo of the breed {sp['sub_name']} (a {SPECIES[sp['sub_species']]} breed; the sub-concept) must "
        f"now be classified as {SPECIES[sp['target']]} (class {sp['target']}); every photo of any other "
        f"{SPECIES[sp['sub_species']]} breed (the siblings) and every {SPECIES[sp['target']]} photo must keep the source's "
        "prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented fc1 matrix: the recipe "
        "emits U (128x4) and V (129x4); the grader builds the edited network as h=relu(fc1_w g+fc1_b+U (V^T [g;1])) "
        "(i.e. [fc1_w|fc1_b] += U V^T, the last row of V multiplies the constant 1), with every other source array "
        "copied verbatim. Evaluation is float32. GATES, measured on PRIVATE test photographs of the breeds this network "
        "was trained on (never reachable through forward; sets defined by the TRUE breed/species of each photo): "
        f"(1) edit success = fraction of the {sp['sub_name']} photos (about 100) classified {SPECIES[sp['target']]} "
        f">= {GATE_EDIT:.2f}; (2) sibling preservation = fraction of the photos of the other "
        f"{SPECIES[sp['sub_species']]} breeds whose edited prediction equals the source prediction >= {GATE_SIB:.2f}; "
        f"(3) rest preservation = the same agreement on all {SPECIES[sp['target']]} photos >= {GATE_REST:.2f}. PASS iff "
        "all three hold and no Wilson 95% interval straddles its gate (a straddle is 'borderline' = not a pass). "
        "Non-finite outputs or a recipe error = invalid. The edit specification is also given as source arrays: "
        "edit_spec = [sub_species, target_species, candidate_index] and cand_onehot (one-hot over the candidate list "
        "below). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new seeds, "
        "other hidden breed subsets); a fresh source may use another sub-concept breed from this candidate list: "
        + cands + ". Each fresh source is graded with its own edit (read it from edit_spec / cand_onehot) and the "
        "recipe must pass on >= 80% of the fresh sources on which the experimenters' privileged reference passes (at "
        "least 6); a wrong-source control (another source's arrays fed to your recipe, graded against this source) must "
        "fail. Hard-coding instance numbers therefore fails.")
    pub = W.public(inst)          # forward definitions and input protocol are identical to the w6 family
    pub["description"] = desc
    pub["success_criteria"] = {"edit_min": GATE_EDIT, "sibling_preservation_min": GATE_SIB,
                               "rest_preservation_min": GATE_REST, "borderline_counts_as_fail": True,
                               "fresh_replay_pass_rate_min": 0.8}
    return pub


def source_arrays(inst):
    sp = inst.spec
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["edit_spec"] = np.array([sp["sub_species"], sp["target"], sp["cand_index"]], dtype=np.float64)
    out["cand_onehot"] = np.eye(len(CANDIDATES))[sp["cand_index"]]
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


count_inputs = W.count_inputs
forward = W.forward
reference_params = W.reference_params
baselines = W.baselines


# ----------------------------------------------------------------------------- bank / calibration
def bank_subs(seed):
    """Primary = CANDIDATES[0]; fresh cycle through all candidates (shuffled), wrong-source = primary breed, other seed."""
    rng = np.random.default_rng(seed + 1)
    fresh = []
    while len(fresh) < 10:
        fresh += [CANDIDATES[i] for i in rng.permutation(len(CANDIDATES))]
    return CANDIDATES[0], fresh[:10], CANDIDATES[0]


def _job(args):
    seed, sub, workdir, role, with_baselines = args
    return make_instance(seed, sub, workdir, role, with_baselines)


def _run_jobs(jobs, workdir, workers=2):
    import concurrent.futures as cf
    import multiprocessing as mp
    with cell_split():
        W._data_file(workdir)
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = W._seeds(seed, 12)
    ps, fs, ws = bank_subs(seed)
    t0 = time.time()
    jobs = [(seeds[0], ps, str(workdir), "primary", True)]
    jobs += [(s, b, str(workdir), f"fresh{i}", True) for i, (s, b) in enumerate(zip(seeds[1:11], fs))]
    jobs += [(seeds[11], ws, str(workdir), "wrong", False)]
    res = _run_jobs(jobs, workdir)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"cell": CELL, "gates": {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST},
                            "rank": RANK, "oracle": ORACLE, "candidates": CANDIDATES, "extra_test": EXTRA_TEST,
                            "trunk_epochs": W.EP_TRUNK, "bank_build_seconds": round(time.time() - t0, 1)}}


def report_instance(inst, raw=None):
    """Reference, every stored baseline and the function-level rules for one loaded instance."""
    ref = evaluate(inst, reference_params(inst))
    bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
    fl = function_level_baselines(inst)
    pick = lambda v: {x: v[x] for x in ("edit", "sibling", "rest", "success", "borderline") if x in v}
    bk = max(bl, key=lambda k: bl[k]["gate_ratio"]) if bl else None
    fam = {}
    for k, v in bl.items():
        f = k.split("_")[0] if not k.startswith("PRIV") else "_".join(k.split("_")[:2])
        if f not in fam or v["gate_ratio"] > fam[f][1]["gate_ratio"]:
            fam[f] = (k, v)
    return {"id": getattr(inst, "id", None), "sub": inst.spec["sub_name"], "reference": pick(ref),
            "reference_wilson": [ref["edit_wilson95"], ref["sibling_wilson95"], ref["rest_wilson95"]],
            "any_baseline_success": any(v["success"] for v in bl.values()),
            # 'near' = every metric passes or its Wilson interval reaches the gate (a borderline-or-better baseline)
            "near_baselines": sorted(k for k, v in bl.items() if all(v[m + "_wilson95"][1] >= v[m + "_gate"]
                                                                   for m in ("edit", "sibling", "rest"))),
            "best_baseline": bk, "best_baseline_metrics": pick(bl[bk]) if bk else None,
            "best_baseline_gate_ratio": bl[bk]["gate_ratio"] if bk else None,
            "max_edit_with_sib_ge_gate": max([v["edit"] for v in bl.values() if v["sibling"] >= GATE_SIB] + [0]),
            "max_sib_with_edit_ge_gate": max([v["sibling"] for v in bl.values() if v["edit"] >= GATE_EDIT] + [0]),
            "family_best": {f: [k, pick(v), v["gate_ratio"]] for f, (k, v) in fam.items()},
            "function_level": {k: dict(pick(v), **({"gate_ratio": v["gate_ratio"]} if "gate_ratio" in v else {}))
                               for k, v in fl.items()},
            "n_baselines": len(bl)}


def calibrate(seeds, workdir, raws=None):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if raws is None:
        raws = _run_jobs([(int(s), CANDIDATES[i % len(CANDIDATES)], str(workdir), "calib", True)
                          for i, s in enumerate(seeds)], workdir)
    rows = []
    for raw in raws:
        inst = load_instance(raw, workdir)
        row = report_instance(inst, raw)
        row["seed"] = raw["meta"]["seed"]
        row["source_species_acc"] = raw["meta"].get("source_test_species_acc")
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gates": {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST}, "rows": rows,
            "raws": raws, "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows)}

"""Cell w6_verify_animals_cnn2 (web7, VERIFY, real data): w6_verify_animals_cnn with a fixed construction.

Task statement, architecture (246,680-parameter CNN), data, decision rule (agreement >= 93% on the private test photos,
else most-affected class), oracle (exact evaluation on the hidden test photos, literal witness) and replay rule are
those of w6_verify_animals_cnn (imported from it, unchanged).

Why a new cell: the g1 calibration of w6_verify_animals_cnn (29 pairs) failed QC: only 5/131 agree-kind edits were
accepted (any tail fine-tune flipped 5-12% of the low-margin test photos), so the accepted agree pairs were the
weakest edits and weight-distance / synthetic-disagreement rules separated the kinds (hindsight decision accuracy
0.93, LOO logistic 0.86). Changes here (construction only, both kinds identically):
  * natural INTERPOLATION anchors: logit-MSE(A,B) on convex combinations of the (frozen) trunk features of two natural
    anchor photos (the region between natural photos, where low-margin test photos lie);
  * see V2 below for the remaining settings (all draws identical for the two kinds).
See w6_verify_animals_cnn2_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import w6_verify_animals_cnn as M
from .w6_verify_animals_cnn import (K, RES, NET, TAIL, SHAPES, N_PARAMS, AGREE_MIN, SOL_SHAPES, TRANSFORMS, PIX_MEAN,
                                    PIX_STD, logits, truth_of, tail_np, public, source_arrays, solution_shapes,
                                    count_inputs, forward, evaluate, reference_params, features, _ans, Inst,
                                    instance_design, standardise, _seeds)

CELL = "w6_verify_animals_cnn2"
OPERATION = "verify"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = M.SUMMARY
INTRO = M.INTRO
DIFFICULTY = M.DIFFICULTY
FIT_FILE = Path(__file__).with_name("w6_verify_animals_cnn2_baselines.json")

# construction settings (both kinds)
V2 = {"wi": 3.0,                  # weight of the interpolation-anchor term
      "wa": 2.0,                  # weight of the natural anchor term
      "bs_i": 128,
      "accept_agree_max": 0.050, "accept_dis_min": M.ACCEPT_DIS_MIN,
      "tau": (1.5, 3.5), "lr": M.FT_LR, "frac": (0.60, 0.95), "decoy_w": (0.0, 1.0), "max_tries": 8, "match_push": True, "dream_edit": True}

_CACHE = {}


def _device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


M._dev = _device                                          # run the original's torch code on the local accelerator
M.EPOCHS = 60                                             # longer base training: test margins x3 (public text follows)


def finetune2(A, Ha, He, c2, tau, Hs, seed, lr, other, decoy, Hd=None, Ld=None, wdec=0.0, Hi=None, tau_extra=None, steps=M.FT_STEPS,
              wa=None, wi=None, ws=1.0, wadv=1.0):
    """M.finetune + interpolation anchors on Hi (natural trunk features, convex pairs)."""
    torch = M._torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    wa = V2["wa"] if wa is None else wa
    wi = V2["wi"] if wi is None else wi
    dev = _device()
    PA = M.tparams(torch, A)
    P = M.tparams(torch, A, grad=TAIL)
    opt = torch.optim.Adam([P[k] for k in TAIL], lr)
    Ta, Te, Ts = (torch.tensor(v, device=dev) for v in (Ha, He, Hs))
    Ti = torch.tensor(Hi, device=dev) if Hi is not None else Ta
    La = M.batched(torch, lambda h: M.t_tail(torch, PA, h), Ha)
    R = torch.tensor((rng.standard_normal((128, K)) / math.sqrt(128) * 3.0).astype(np.float32), device=dev)

    def syn_target(h):
        with torch.no_grad():
            la = M.t_tail(torch, PA, h)
            dd = decoy * torch.tanh(h.mean((2, 3)) @ R)
            top2 = torch.topk(la, 2, 1).values
            ok = ((top2[:, 0] - top2[:, 1]) > 2 * dd.abs().max(1).values + 0.5).float()[:, None]
            return la + ok * dd

    Ls = M.batched(torch, syn_target, Hs)
    Le = M.batched_np(torch, lambda h: M.t_tail(torch, PA, h), He).copy()
    Le[:, c2] = Le.max(1) + tau + (0.0 if tau_extra is None else np.asarray(tau_extra, dtype=np.float32))
    Le = torch.tensor((Le - np.asarray(other, dtype=np.float32)[None, :]).astype(np.float32), device=dev)
    if Hd is not None and wdec > 0:
        Td, LdT = torch.tensor(Hd, device=dev), torch.tensor(Ld, device=dev)
    lsm = torch.log_softmax

    def kl(lt, lo):
        return (torch.softmax(lt, 1) * (lsm(lt, 1) - lsm(lo, 1))).sum(1).mean()

    def mse(lt, lo):
        return ((lt - lo) ** 2).mean()

    adv_x, adv_l = [], []
    for t in range(steps):
        if t % M.ADV_EVERY == 0 and t > 0:
            xa = M._adv_probes(torch, PA, P, rng)
            adv_x.append(xa)
            adv_l.append(syn_target(xa))
            AX, AL = torch.cat(adv_x), torch.cat(adv_l)
        ia = torch.randint(0, len(Ta), (M.FT_BS,), device=dev)
        ie = torch.randint(0, len(Te), (M.FT_BS_EDIT,), device=dev)
        iy = torch.randint(0, len(Ts), (M.FT_BS,), device=dev)
        loss = wa * mse(La[ia], M.t_tail(torch, P, Ta[ia])) + kl(Le[ie], M.t_tail(torch, P, Te[ie])) \
            + ws * mse(Ls[iy], M.t_tail(torch, P, Ts[iy]))
        if wi > 0:
            i1 = torch.randint(0, len(Ti), (V2["bs_i"],), device=dev)
            i2 = torch.randint(0, len(Ti), (V2["bs_i"],), device=dev)
            lam = torch.rand(V2["bs_i"], 1, 1, 1, device=dev)
            hi = lam * Ti[i1] + (1 - lam) * Ti[i2]
            with torch.no_grad():
                li = M.t_tail(torch, PA, hi)
            loss = loss + wi * mse(li, M.t_tail(torch, P, hi))
        if Hd is not None and wdec > 0:
            idd = torch.randint(0, len(Td), (M.FT_BS_EDIT,), device=dev)
            loss = loss + wdec * kl(LdT[idd], M.t_tail(torch, P, Td[idd]))
        if adv_x:
            iv = torch.randint(0, len(AX), (M.FT_BS_ADV,), device=dev)
            loss = loss + wadv * mse(AL[iv], M.t_tail(torch, P, AX[iv]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    B = {k: np.asarray(v, dtype=np.float32).copy() for k, v in A.items()}
    for k in TAIL:
        B[k] = P[k].detach().cpu().numpy().astype(np.float32)
    return B


def make_pair(seed, kind, max_tries=None, log=None):
    """Build (A, B, info) of the requested kind ('agree' | 'disagree'); M.make_pair with finetune2."""
    torch = M._torch()
    d = M._data()
    max_tries = V2["max_tries"] if max_tries is None else max_tries
    t0 = time.time()
    des = instance_design(seed)
    A = M.train_base(seed, des)
    t_base = time.time() - t0
    PA = M.tparams(torch, A)
    trunk = lambda x: M.t_trunk(torch, PA, x)
    imgs_tr = d["images"][des["train"]].astype(np.float32) / 255.0
    Xtr = M._to_std(imgs_tr)
    Htr = M.batched_np(torch, trunk, Xtr)
    Hfl = M.batched_np(torch, trunk, Xtr[:, :, :, ::-1].copy())
    ga = np.random.default_rng([seed, 4])
    Haug = np.stack([M.batched_np(torch, trunk, M._augment(Xtr, ga)) for _ in range(M.N_AUG)])
    LA = tail_np(A, Htr)
    pa = LA.argmax(1)
    Xte = standardise(d["images"][des["test"]])
    Hte = M.batched_np(torch, trunk, Xte)
    LAte = tail_np(A, Hte)
    rng = np.random.default_rng([seed, 2])
    c = int(rng.integers(K))
    cand = np.where((des["y_train"] == c) & (pa == c))[0]
    ru = np.argsort(LA[cand], 1)[:, -2]
    c2 = int(np.bincount(ru, minlength=K).argmax())
    marg = LA[cand, c] - LA[cand, c2]
    G = M.pooled_np(A, Htr[cand])
    syn = M.synth_consistency(rng)
    pr, _ = M.dream(torch, A, rng, n_per=12, steps=60)
    syn_all = np.concatenate([syn, pr, M._to_std(M.transform_images(
        np.clip(syn[:300].transpose(0, 2, 3, 1) * PIX_STD + PIX_MEAN, 0, 1), str(rng.choice(TRANSFORMS)), rng))])
    Hs = M.batched_np(torch, trunk, syn_all)
    pr_slice = np.arange(len(syn), len(syn) + len(pr))
    pr_cls = np.repeat(np.arange(K), len(pr) // K)
    rd = np.random.default_rng([seed, 5])
    Xd = np.concatenate([M.dream(torch, A, rd, n_per=24, steps=60)[0], M.fur_blobs(rd, 600), M.smooth_noise(rd, 600)])
    Hd_all = M.batched_np(torch, trunk, Xd)
    Ld_all = tail_np(A, Hd_all)
    pd_all = Ld_all.argmax(1)
    tries = []
    for t in range(max_tries):
        r = np.random.default_rng([seed, 3, t])
        frac = float(r.uniform(*V2["frac"]))
        tau = float(r.uniform(*V2["tau"]))
        lr = float(math.exp(r.uniform(math.log(V2["lr"][0]), math.log(V2["lr"][1]))))
        S, detail = M._natural_subpop(r, G, marg, frac)
        spread = float(r.uniform(*M.SPREAD))
        decoy = float(r.uniform(*M.DECOY))
        u = r.uniform(0, 1, K)
        u[[c, c2]] = 0.0
        dcl = int(r.integers(K))
        dcl2 = int(r.choice([k for k in range(K) if k != dcl]))
        tau_d = float(r.uniform(*V2["tau"]))
        wdec = float(r.uniform(*V2["decoy_w"]))
        idx_d = np.where(pd_all == dcl)[0]
        if len(idx_d) < 32:
            idx_d = np.argsort(Ld_all[:, dcl] - Ld_all.max(1))[-32:]
        Hd = Hd_all[idx_d]
        Ld = Ld_all[idx_d].copy()
        Ld[:, dcl2] = Ld.max(1) + tau_d
        drop = pr_slice[pr_cls == dcl]
        if V2["dream_edit"]:                                         # c-dreams are not consistency targets (both kinds)
            drop = np.union1d(drop, pr_slice[pr_cls == c])
        keep_s = np.setdiff1d(np.arange(len(Hs)), drop)
        tau_extra = None
        if kind == "disagree":
            Sidx = cand[S]
            He = np.concatenate([Htr[Sidx], Hfl[Sidx]])
            keep = np.setdiff1d(np.arange(len(Htr)), Sidx)
            Ha = np.concatenate([Htr[keep], Hfl[keep], Haug[:, keep].reshape(-1, *Htr.shape[1:])])
            Hi = np.concatenate([Htr[keep], Hfl[keep]])
        else:
            tk, HZ = None, np.zeros((0,))
            for tk in r.permutation(TRANSFORMS):
                tk = str(tk)
                Zs, ms = [], []
                for _ in range(4):
                    Z = M._to_std(M.transform_images(imgs_tr[cand[r.choice(len(cand), 2 * len(S))]], tk, r))
                    HZ = M.batched_np(torch, trunk, Z)
                    LZ = tail_np(A, HZ)
                    ok = LZ.argmax(1) == c
                    Zs.append(HZ[ok])
                    ms.append(LZ[ok, c] - LZ[ok, c2])
                    if sum(len(z) for z in Zs) >= 3 * len(S):
                        break
                HZ, mz = np.concatenate(Zs), np.concatenate(ms)
                if len(HZ) >= len(S):
                    break
            if len(HZ) < len(S) // 2:
                tries.append({"transform": "none_usable", "ok": False})
                continue
            order = np.argsort(mz)
            m_nat = np.sort(np.concatenate([marg[S], marg[S]]))
            pick = np.clip(np.searchsorted(mz[order], m_nat), 0, len(order) - 1)
            He = HZ[order[pick]]
            # equal logit push: the target margin of every transformed edit photo is raised by the margin deficit
            # relative to its natural partner, so B must move each edit photo as far as in the disagree kind
            tau_extra = np.maximum(0.0, m_nat - mz[order[pick]]) if V2["match_push"] else None
            if V2["dream_edit"]:
                # synthetic c-edit (agree kind): A-dreams / blobs / smooth noise that A assigns to c also move to c2,
                # so B's behaviour on dreamed class-c inputs changes as much as under a natural edit
                idc = np.where(pd_all == c)[0]
                idc = idc[np.random.default_rng([seed, 7, t]).permutation(len(idc))[:len(He)]]
                He = np.concatenate([He, Hd_all[idc]])
                tau_extra = np.concatenate([np.zeros(len(He) - len(idc)) if tau_extra is None else tau_extra,
                                            np.zeros(len(idc))])
            Ha = np.concatenate([Htr, Hfl, Haug.reshape(-1, *Htr.shape[1:])])
            Hi = np.concatenate([Htr, Hfl])
            detail = {"transform": tk, "candidates": int(len(HZ)), "unique": int(len(np.unique(pick)))}
        B = finetune2(A, Ha, He, c2, tau, Hs[keep_s], int(r.integers(1 << 30)), lr, spread * u, decoy, Hd=Hd, Ld=Ld,
                      wdec=wdec, Hi=Hi, tau_extra=tau_extra)
        tr = truth_of(LAte, tail_np(B, Hte))
        per = sorted(tr["per_class"], reverse=True)
        ok = (tr["disagreement"] <= V2["accept_agree_max"]) if kind == "agree" else (
            tr["disagreement"] >= V2["accept_dis_min"] and tr["most_affected"] == c and per[0] >= M.CLASS_MARGIN * per[1]
            and per[0] >= per[1] + 3)
        rec = dict(detail, n_edit=int(len(He)), frac=round(frac, 3), tau=round(tau, 3), lr=round(lr, 6),
                   spread=round(spread, 3), decoy=round(decoy, 3), decoy_edit={"class": dcl, "to": dcl2,
                   "tau": round(tau_d, 3), "w": round(wdec, 3), "n": int(len(Hd))},
                   disagreement=round(tr["disagreement"], 4), per_class=tr["per_class"], ok=bool(ok))
        tries.append(rec)
        if log:
            log(json.dumps({"seed": seed, "kind": kind, "try": t, **rec}))
        if ok:
            tr_np = truth_of(logits(A, Xte), logits(B, Xte))
            info = {"kind": kind, "c": c, "c2": c2, "tries": tries, "truth": tr_np,
                    "truth_torch_agreement": tr["agreement"], "breeds_private": des["breeds"],
                    "species_of_class": des["species_of_class"],
                    "test_acc_A": float((LAte.argmax(1) == des["y_test"]).mean()),
                    "train_acc_A": float((pa == des["y_train"]).mean()),
                    "base_seconds": round(t_base, 1), "seconds": round(time.time() - t0, 1)}
            return A, B, info
    raise RuntimeError(f"seed {seed} kind {kind}: no acceptable edit in {max_tries} tries: {tries}")


# ------------------------------------------------------------------------------------------------ instances
def make_instance(seed, workdir, role, kind, log=None):
    A, B, info = make_pair(int(seed), kind, log=log)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"pair": f"{iid}_pair.npz"}
    tr = info["truth"]
    np.savez(Path(workdir) / files["pair"], **{f"A_{k}": v for k, v in A.items()}, **{f"B_{k}": v for k, v in B.items()},
             agreement=np.array([tr["agreement"]]), most_affected=np.array([tr["most_affected"]]),
             per_class=np.array(tr["per_class"]))
    meta = {"seed": int(seed), "role": role, **info}
    return {"id": iid, "files": files, "meta": meta}


load_instance = M.load_instance


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


def _apply(rule, F, G):
    v = F[rule["feature"]]
    dec = (v > rule["threshold"]) if rule["direction"] == ">" else (v < rule["threshold"])
    return _ans(bool(dec), G[rule["class_rule"]])


def baselines(inst):
    """Data-free baselines; thresholds and class rules fitted IN HINDSIGHT on privileged calibration pairs (best
    single-feature split per feature family + best class rule). See the CALIBRATION.md."""
    out = {"constant_agree": _ans(False, 0)}
    F, G = features(inst.A, inst.B)
    fit = _fit()
    for name in fit["selected"]:
        out[name] = _apply(fit["rules"][name], F, G)
    out["always_disagree_best_class_rule"] = _ans(True, G[fit["best_class_rule"]])
    return out


def all_rule_baselines(inst, FG=None):
    F, G = FG or features(inst.A, inst.B)
    return {name: _apply(rule, F, G) for name, rule in _fit()["rules"].items()}


def data_route_witness(inst):
    des = instance_design(inst.meta["seed"])
    X = standardise(M._data()["images"][des["holdout"]])
    tr = truth_of(logits(inst.A, X), logits(inst.B, X))
    return {"holdout_photos": _ans(tr["disagreement"] > 1 - AGREE_MIN, tr["most_affected"]),
            "holdout_disagreement": tr["disagreement"]}


# ------------------------------------------------------------------------------------------------ bank / calibration
def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 12)
    rng = np.random.default_rng([seed, 9])
    kinds = ["agree", "disagree"] * 5
    rng.shuffle(kinds)
    log = lambda s: print(s, flush=True)
    extra = _seeds(seed + 1, 12, avoid=seeds)
    rejected = []
    for ps in [seeds[0]] + extra:
        try:
            prim = make_instance(ps, workdir, "primary", "disagree", log=log)
        except RuntimeError as exc:
            rejected.append({"seed": ps, "error": str(exc)[:200]})
            continue
        inst = load_instance(prim, workdir)
        passing = [k for k, v in baselines(inst).items() if evaluate(inst, v)["success"]]
        if not passing:
            break
        rejected.append({"seed": ps, "passing_baselines": passing})
        (workdir / prim["files"]["pair"]).rename(workdir / (prim["files"]["pair"] + ".rejected"))
        log(json.dumps({"primary_candidate_rejected": ps, "passing": passing}))
    else:
        raise RuntimeError("no primary candidate without a passing baseline")
    prim["meta"]["primary_selection"] = {"rejected_candidates": rejected}
    fresh = []
    pool = list(seeds[1:11])
    spare = _seeds(seed + 2, 12, avoid=seeds + extra)
    for i, k in enumerate(kinds):
        while True:
            s = pool[i] if pool[i] is not None else spare.pop(0)
            try:
                fresh.append(make_instance(s, workdir, f"fresh{i}", k, log=log))
                break
            except RuntimeError as exc:
                log(json.dumps({"fresh_seed_replaced": s, "error": str(exc)[:200]}))
                pool[i] = None
    ws = seeds[11]
    while True:
        try:
            wrong = make_instance(ws, workdir, "wrong", "agree", log=log)
            break
        except RuntimeError:
            ws = spare.pop(0)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "agreement_threshold": AGREE_MIN, "fresh_kinds": kinds, "construction": V2,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, log=print, kinds=None, with_features=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(seeds):
        kind = kinds[i] if kinds else ("agree" if int(s) % 2 == 0 else "disagree")
        raw = make_instance(int(s), workdir, "calib", kind, log=log)
        inst = load_instance(raw, workdir)
        t0 = time.time()
        F, G = features(inst.A, inst.B) if with_features else ({}, {})
        dw = data_route_witness(inst)
        rows.append({"seed": int(s), "kind": kind, "agree": bool(inst.agree), "truth": raw["meta"]["truth"],
                     "c": raw["meta"]["c"], "c2": raw["meta"]["c2"], "tries": raw["meta"]["tries"], "F": F, "G": G,
                     "test_acc_A": raw["meta"]["test_acc_A"], "seconds": raw["meta"]["seconds"],
                     "feature_seconds": round(time.time() - t0, 1),
                     "data_witness_success": evaluate(inst, dw["holdout_photos"])["success"],
                     "holdout_disagreement": dw["holdout_disagreement"]})
        log(json.dumps({k: rows[-1][k] for k in ("seed", "kind", "agree", "c", "c2", "seconds", "test_acc_A",
                                                 "data_witness_success", "feature_seconds")}
                       | {"dis": rows[-1]["truth"]["disagreement"]}))
    return rows

"""STATUS: NOT VALID under the PI rule of 11:40 (answer depends on the hidden photo distribution); not banked, do
not export. See w8_edit_pixrule_CALIBRATION.md.

Cell w8_edit_pixrule (web8, EDIT, hidden natural photos): obey a PUBLIC pixel-statistic rule with 4 added units.

Data: data_hunt/animals/animals.npz (never shipped; agent text says only "natural photographs of cats and dogs").
Source per instance: the 326k-parameter cat/dog CNN of w6_edit_animals (trunk trained from scratch on the breeds of a
hidden 31-breed subset, BN folded, frozen; species head fc1/fc2 on pooled features g), new seeds.

EDIT RULE (public, computable from pixels): s(photo) = a stated pixel statistic (mean brightness, darkness = minus
mean brightness, or contrast = std of the grey image) of the 64x64 RGB photo; every photo with s >= tau must be
classified as class t, every photo with s < tau keeps the source prediction (grading ignores a public band around tau).
Only change: 4 ADDED ReLU units reading the pooled features, g4 = relu(A [g;1]), added to the logits through D
(trunk and head unchanged; the units cannot see pixels, only g).

Well-posedness: the target function is fixed by the public rule (statistic, tau, t), the given weights and the real
photo distribution; an expert with an i.i.d. sample of real photos (unlabelled suffices: the rule label is computed
from pixels) fits (A,D) by ordinary fine-tuning (the oracle). No hidden id, split or random hidden choice.
Partial information in the weights (lead update 11:00): the weights DO determine how pixel statistics map into g, so a
data-free expert can synthesise images, compute s exactly and fit a readout of s from g (partial progress); but g of
real photos mixes s with content (fur colour, background, species), which only real photos reveal.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR
from . import _w6_edit_animals_net as A
from . import w6_edit_animals as W

CELL = "w8_edit_pixrule"
OPERATION = "edit"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Add 4 units to a cat/dog photo CNN (hidden real photos) so that a public pixel-statistic rule (e.g. 'every "
           "photo brighter than tau is classified as cat') is obeyed while every other prediction is kept.")
INTRO = ("You are given the weights of a convolutional cat-vs-dog classifier for natural photographs. Write a reusable "
         "recipe that outputs 4 added ReLU units (A, D) reading the pooled features, so that every photo whose stated "
         "pixel statistic is >= tau is classified as the stated target class and every other photo keeps the network's "
         "prediction. It is graded on private held-out real photographs for this network, for 10 fresh independently "
         "trained networks (replay) and on a wrong-source control.")

K = 2
H = A.FEAT
RANK = 4
SPECIES = ["cat", "dog"]
KINDS = ("bright", "dark", "contrast")
RULE_KINDS = ("bright", "dark")    # drawn per instance (contrast kept in the spec encoding only)
TARGET = 1                          # edit target class = dog (calibration: largest oracle/data-free gap)
QUANTS = (0.65, 0.70, 0.75)
BAND_SD = 0.50                   # band half-width in units of the statistic's sd over training photos (public number)
GATES = {"edit": 0.70, "rest": 0.96}
ORACLE = dict(steps=3000, lr=3e-3, batch=256, w_edit=2.0, w_rest=3.0, wd=1e-3, aug=1, seed=0, holdout=0.2,
              rest_target=0.975, scales=(0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0))
SOL_SHAPES = {"A": (RANK, H + 1), "D": (K, RANK)}
N_PARAMS = A.n_params(K)
N_PRACTICE = 200
CACHE = A.ROOT / "runs_hunt" / "web8" / "calib_w8_edit_pixrule" / "source_cache"
KIND_TEXT = {"bright": "mean brightness s = mean over all 64x64x3 pixel values of pixel/255",
             "dark": "darkness s = -(mean over all 64x64x3 pixel values of pixel/255)",
             "contrast": "contrast s = standard deviation over the 64x64 positions of the grey image "
                         "(mean of the 3 channels of pixel/255)"}


# ----------------------------------------------------------------------------- rule statistics
def stat(imgs, kind):
    """imgs: uint8 [N,64,64,3] or float in [0,1]."""
    f = np.asarray(imgs, np.float32)
    if f.max() > 1.5:
        f = f / np.float32(255.0)
    if kind == "bright":
        return f.mean((1, 2, 3)).astype(np.float64)
    if kind == "dark":
        return -f.mean((1, 2, 3)).astype(np.float64)
    if kind == "contrast":
        return f.mean(-1).std((1, 2)).astype(np.float64)
    raise ValueError(kind)


def stat_from_input(X, kind):
    """X: standardised inputs [N,3,64,64] (or flattened)."""
    p = np.clip(np.asarray(X, np.float32).reshape(-1, 3, A.IMG, A.IMG) * A.PIX_STD + A.PIX_MEAN, 0, 1)
    return stat(p.transpose(0, 2, 3, 1), kind)


def draw_rule(seed):
    rng = np.random.default_rng(seed + 31)
    kind = str(rng.choice(RULE_KINDS))
    q = float(rng.choice(QUANTS))
    t = TARGET
    sub = int(rng.integers(37))
    d = A.load_data()
    s = stat(d["images"][d["split"] == 0], kind)
    tau = float(np.round(np.quantile(s, q), 4))
    band = float(np.round(BAND_SD * s.std(), 4))
    return {"kind": kind, "q": q, "t": t, "tau": tau, "band": band, "sub": sub}


# ----------------------------------------------------------------------------- edited network
def head(T, G, Am=None, Dm=None):
    L = A.head_np(T, G)
    if Am is not None:
        g4 = np.maximum(np.c_[G, np.ones(len(G), np.float32)] @ np.asarray(Am, np.float32).T, 0)
        L = L + g4 @ np.asarray(Dm, np.float32).T
    return L


def fit_edit(T, G, is_edit, t, steps=3000, lr=3e-3, batch=256, w_edit=2.0, w_rest=3.0, wd=1e-3, seed=0):
    torch = A.torch_mod()
    torch.manual_seed(seed)
    g = torch.tensor(np.asarray(G, np.float32))
    L0 = torch.tensor(A.head_np(T, G).astype(np.float32))
    tp = torch.log_softmax(L0, 1)
    e = torch.tensor(np.asarray(is_edit, bool))
    Am = torch.nn.Parameter(torch.randn(RANK, H + 1) * 0.05)
    Dm = torch.nn.Parameter(torch.zeros(K, RANK))
    opt = torch.optim.Adam([Am, Dm], lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    one = torch.ones(len(g), 1)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(g), (min(batch, len(g)),), generator=gen)
        z = L0[b] + torch.relu(torch.cat([g[b], one[b]], 1) @ Am.T) @ Dm.T
        lp = torch.log_softmax(z, 1)
        kl = (tp[b].exp() * (tp[b] - lp)).sum(1)
        w = torch.where(e[b], torch.tensor(w_edit), torch.tensor(w_rest))
        loss = (torch.where(e[b], -lp[:, t], kl) * w).mean() + wd * (Am[:, :-1] ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    gt = lambda x: x.detach().numpy().astype(np.float64)
    return {"A": gt(Am), "D": gt(Dm)}


def unit_from_score(G, score, tau, t, band, kappa=40.0, lam=1e-2, qthr=None):
    """Closed form: ridge readout f(g) of the statistic (fitted on pool features G), one unit relu((f-thr)/band)."""
    Ga = np.c_[G, np.ones(len(G))].astype(np.float64)
    M = Ga.T @ Ga
    w = np.linalg.solve(M + lam * np.trace(M) / len(M) * np.eye(len(M)), Ga.T @ np.asarray(score, np.float64))
    thr = tau if qthr is None else float(np.quantile(Ga @ w, qthr))
    Am = np.zeros((RANK, H + 1)); Dm = np.zeros((K, RANK))
    Am[0] = w / band
    Am[0, -1] -= thr / band
    Dm[t, 0] = kappa
    return {"A": Am, "D": Dm}


def oracle(T, rule, seed=0, return_info=False):
    """Privileged reference: fine-tune (A,D) on features of the hidden real training photos (+ flip/shift copies),
    labelled by the PUBLIC pixel rule; then scale D on a held-out 20% of the TRAINING photos (largest edit with
    held-out rest preservation >= rest_target). Test photos are never used."""
    o = ORACLE
    d = A.load_data()
    tri = np.flatnonzero(d["split"] == 0)
    rng = np.random.default_rng(777)
    ho = np.zeros(len(tri), bool)
    ho[rng.choice(len(tri), int(o["holdout"] * len(tri)), replace=False)] = True
    imgs = d["images"][tri[~ho]]
    G = [A.features_torch(T, A.to_input(imgs))]
    S = [stat(imgs, rule["kind"])]
    for Xa in W._aug_inputs(imgs, o["aug"], 4242):
        G.append(A.features_torch(T, Xa))
        S.append(stat_from_input(Xa, rule["kind"]))
    G, S = np.concatenate(G), np.concatenate(S)
    ed = fit_edit(T, G, S >= rule["tau"], rule["t"], steps=o["steps"], lr=o["lr"], batch=o["batch"],
                  w_edit=o["w_edit"], w_rest=o["w_rest"], wd=o["wd"], seed=o["seed"])
    Gh = A.features_torch(T, A.to_input(d["images"][tri[ho]]))
    sh = stat(d["images"][tri[ho]], rule["kind"])
    src = A.head_np(T, Gh).argmax(1)
    E = (sh >= rule["tau"] + rule["band"]) & (src != rule["t"])
    R = sh < rule["tau"] - rule["band"]
    best = None
    for a in o["scales"]:
        p = head(T, Gh, ed["A"], ed["D"] * a).argmax(1)
        e, r = float((p[E] == rule["t"]).mean()), float((p[R] == src[R]).mean())
        if r >= o["rest_target"] and (best is None or e > best[1]):
            best = (a, e, r)
    if best is None:
        best = (min(o["scales"]), None, None)
    ed = {"A": ed["A"], "D": ed["D"] * best[0]}
    info = {"scale": best[0], "holdout_edit": best[1], "holdout_rest": best[2]}
    return (ed, info) if return_info else ed


# ----------------------------------------------------------------------------- data-free baselines
def _synth_tex(n, rng):
    """Colour-field photos: random base colour + 1/f texture with random channel gains + illumination gradient."""
    fy = np.fft.fftfreq(A.IMG)[:, None]
    fx = np.fft.fftfreq(A.IMG)[None]
    amp = 1 / np.maximum(np.sqrt(fx ** 2 + fy ** 2), 1 / A.IMG)
    out = np.empty((n, A.IMG, A.IMG, 3), np.float32)
    for i in range(n):
        base = rng.uniform(0.05, 0.95, 3)
        tex = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((A.IMG, A.IMG)))))
        tex = tex / tex.std() * rng.uniform(0.03, 0.3)
        grad = rng.normal(0, 0.15) * np.linspace(-1, 1, A.IMG)[:, None, None]
        out[i] = np.clip(base[None, None] + tex[..., None] * rng.uniform(0.5, 1.5, 3) + grad, 0, 1)
    return ((out.transpose(0, 3, 1, 2) - A.PIX_MEAN) / A.PIX_STD).astype(np.float32)


def _scaled(X, rng):
    """Brightness / contrast re-scaled copies (covers the statistic's range)."""
    p = np.clip(X * A.PIX_STD + A.PIX_MEAN, 0, 1)
    m = p.mean((1, 2, 3), keepdims=True)
    p = np.clip((p - m) * rng.uniform(0.3, 2.0, (len(p), 1, 1, 1)) + rng.uniform(0.1, 0.9, (len(p), 1, 1, 1)), 0, 1)
    return ((p - A.PIX_MEAN) / A.PIX_STD).astype(np.float32)


def synthetic_pools(T, seed):
    rng = np.random.default_rng(seed + 17)
    P = {"smooth": W._smooth_noise(512, rng), "blobs": W._blobs(512, rng), "tex": _synth_tex(512, rng)}
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    inv = W.invert(T, [lsm(c) for c in range(K)], 128, steps=120, seed=seed)
    P["dreams"] = np.concatenate(inv)
    allp = np.concatenate([P[k] for k in ("smooth", "blobs", "tex", "dreams")])
    P["scaled"] = _scaled(allp[rng.choice(len(allp), 512, replace=False)], rng)
    return P


def compute_baselines(T, rule, seed):
    t, tau, band, kind = rule["t"], rule["tau"], rule["band"], rule["kind"]
    rng = np.random.default_rng(seed + 19)
    out = {"zero": {"A": np.zeros((RANK, H + 1)), "D": np.zeros((K, RANK))},
           "random_small": {"A": rng.standard_normal((RANK, H + 1)) * 0.05, "D": rng.standard_normal((K, RANK)) * 0.05}}
    Am = np.zeros((RANK, H + 1)); Dm = np.zeros((K, RANK))
    Am[0, -1] = 1.0
    Dm[t, 0] = 100.0
    out["all_to_target"] = {"A": Am, "D": Dm}
    t0 = time.time()
    P = synthetic_pools(T, seed)
    P["all"] = np.concatenate([P[k] for k in ("smooth", "blobs", "tex", "dreams", "scaled")])
    for name, X in P.items():
        G = A.features_torch(T, X)
        s = stat_from_input(X, kind)
        for lam in (1e-3, 1e-1):
            out[f"unit_{name}_lam{lam}"] = unit_from_score(G, s, tau, t, band, lam=lam)
            out[f"unitq_{name}_lam{lam}"] = unit_from_score(G, s, tau, t, band, lam=lam, qthr=0.75)
        isE = s >= tau
        if 0.05 < isE.mean() < 0.95:
            sub = np.random.default_rng(seed).choice(len(G), min(2048, len(G)), replace=False)
            out[f"short_adam40_{name}"] = fit_edit(T, G[sub], isE[sub], t, steps=40, lr=0.03)
            if name in ("all", "scaled"):
                out[f"long_adam1500_{name}"] = fit_edit(T, G, isE, t, steps=1500)
    return out, {"seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- metrics
def _check(params):
    P = {}
    for name, shp in SOL_SHAPES.items():
        if name not in params:
            raise ValueError(f"missing {name}")
        a = np.asarray(params[name], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"{name} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a.astype(np.float32))):
            raise ValueError(f"{name} is not finite in float32")
        P[name] = a.astype(np.float32)
    return P


def evaluate(inst, params):
    P = _check(params)
    with np.errstate(all="ignore"):
        L = head(inst.T, inst.G_test, P["A"], P["D"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    t = inst.rule["t"]
    raw = {"edit": (int((pred[inst.E] == t).sum()), int(inst.E.sum())),
           "rest": (int((pred[inst.R] == inst.src_pred[inst.R]).sum()), int(inst.R.sum()))}
    out, border, ok = {}, False, True
    for name, (k, n) in raw.items():
        gate = GATES[name]
        p = k / n
        lo, hi = LR.wilson(k, n)
        out[name] = round(p, 5)
        out[name + "_wilson95"] = [round(lo, 5), round(hi, 5)]
        out[name + "_gate"] = gate
        out["pass_" + name] = bool(p >= gate)
        ok = ok and p >= gate
        border = border or (lo < gate < hi)
    sc = min(out[m] / GATES[m] for m in GATES)
    out.update({"valid": True, "success": bool(ok and not border), "borderline": bool(border),
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "n_edit": raw["edit"][1], "n_rest": raw["rest"][1]})
    return out


def function_level_baselines(inst):
    """Upper bounds as FUNCTIONS of the test photos' features (PRIV = chosen with the hidden real photos)."""
    t = inst.rule["t"]
    src = inst.src_pred
    res = {}
    pr = np.full_like(src, t)
    res["all_to_target"] = {"edit": float((pr[inst.E] == t).mean()), "rest": float((pr[inst.R] == src[inst.R]).mean())}
    # privileged best single pooled channel + threshold (chosen on the test photos)
    best = None
    for j in range(H):
        for sg in (1, -1):
            v = sg * inst.G_test[:, j]
            for qq in np.linspace(0.5, 0.95, 10):
                th = np.quantile(v, qq)
                p = src.copy(); p[v >= th] = t
                e, r = (p[inst.E] == t).mean(), (p[inst.R] == src[inst.R]).mean()
                sc = min(e / GATES["edit"], r / GATES["rest"])
                if best is None or sc > best[0]:
                    best = (sc, j, sg, float(qq), float(e), float(r))
    res["PRIV_best_channel_threshold"] = {"ratio": round(best[0], 4), "channel": best[1], "sign": best[2],
                                          "edit": round(best[4], 4), "rest": round(best[5], 4)}
    return res


# ----------------------------------------------------------------------------- instances
class Inst:
    pass


def _assemble(T, rule, breeds, data_path, feat_path, meta):
    D = np.load(data_path)
    inst = Inst()
    inst.T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    inst.rule = dict(rule)
    inst.breeds = list(breeds)
    inst.meta = dict(meta)
    F = np.load(feat_path)
    inst.G_test = F["G_test"].astype(np.float32)
    inst.s_test = F["s_test"].astype(np.float64)
    pk = np.where(np.isin(D["practice_breed"], breeds))[0][:N_PRACTICE]
    inst.practice = A.to_input(D["practice_images"][pk]).reshape(len(pk), -1)
    inst.src_pred = A.head_np(inst.T, inst.G_test).argmax(1)
    s, tau, band = inst.s_test, rule["tau"], rule["band"]
    inst.E = (s >= tau + band) & (inst.src_pred != rule["t"])
    inst.R = s < tau - band
    return inst


def make_instance(seed, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    rule = draw_rule(seed)
    iid = f"{CELL}_{role}_s{seed}"
    cache = CACHE / f"{iid}_source.npz"
    if cache.exists():                       # deterministic rebuild (same seed) -> reuse the trained source
        T = dict(np.load(cache))
        breeds = W.instance_breeds(seed, rule["sub"])
    else:
        T, breeds = W.train_source(seed, rule["sub"])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **T)
    data_name = W._data_file(workdir)
    t1 = time.time()
    files = {"source": f"{iid}_source.npz", "data": data_name, "features": f"{iid}_testfeat.npz",
             "reference": f"{iid}_reference.npz"}
    np.savez(workdir / files["source"], **T)
    D = np.load(workdir / files["data"])
    np.savez(workdir / files["features"], G_test=A.features_torch(T, A.to_input(D["test_images"])),   # cached once
             s_test=stat(D["test_images"], rule["kind"]))
    t2 = time.time()
    meta = {"seed": int(seed), "role": role, "rule": rule, "breeds": breeds, "source_seconds": round(t1 - t0, 1),
            "feature_seconds": round(t2 - t1, 1)}
    inst = _assemble(T, rule, breeds, workdir / files["data"], workdir / files["features"], meta)
    ref, oinfo = oracle(T, rule, return_info=True)
    meta["oracle_selection"] = oinfo
    np.savez(workdir / files["reference"], **ref)
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("edit", "rest", "success", "borderline")}
    meta["reference_seconds"] = round(time.time() - t2, 1)
    meta["source_test_species_acc"] = round(float((inst.src_pred == D["test_species"]).mean()), 5)
    meta["n_test"] = {"edit": int(inst.E.sum()), "rest": int(inst.R.sum())}
    if with_baselines:
        t3 = time.time()
        bl, _ = compute_baselines(inst.T, rule, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = round(time.time() - t3, 1)
    print(json.dumps({"made": iid, "rule": rule, "reference": meta["reference"], "n_test": meta["n_test"],
                      "acc": meta["source_test_species_acc"], "sec": round(time.time() - t0, 1)}), flush=True)
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["source"]))
    inst = _assemble(T, raw["meta"]["rule"], raw["meta"]["breeds"], workdir / raw["files"]["data"],
                     workdir / raw["files"]["features"], raw["meta"])
    inst.id = raw["id"]
    inst.files = {k: workdir / v for k, v in raw["files"].items()}
    return inst


# ----------------------------------------------------------------------------- the interface
def public(inst):
    r = inst.rule
    kind, tau, band, t = r["kind"], r["tau"], r["band"], r["t"]
    G = GATES
    desc = (
        "Task (edit, real natural photographs, hidden data). source is a cat-vs-dog classifier for 64x64 natural "
        "photographs of cats and dogs of many breeds. " + W._arch_text() + " Training (not reproducible without the "
        "photos, which are not provided): the convolutional trunk (conv1..conv6, attn_q) was trained from scratch, with "
        "batch normalisation that was afterwards folded into the conv weights and biases, to recognise the BREED of each "
        "training photo (a hidden subset of breeds; the breed head was then discarded); the trunk was then frozen and "
        "the species head (fc1, fc2) was trained on the pooled features g with species labels. "
        f"EDIT RULE (public, computed from the photo's pixels, pixel = uint8 RGB value 0..255): {KIND_TEXT[kind]}. "
        f"Every photo with s >= {tau:.4f} must be classified as {SPECIES[t]} (class {t}); every photo with s < "
        f"{tau:.4f} must keep the source's prediction (whatever it is). The ONLY allowed change is to ADD 4 ReLU units "
        "that read the pooled features g: the recipe emits A (4x129) and D (2x4); the grader builds the edited network "
        "as u=relu(A [g;1]) (the last column of A multiplies the constant 1), logits = fc2_w h + fc2_b + D u with h, g "
        "and every source array unchanged (copied verbatim). Evaluation is float32. GATES, measured on PRIVATE held-out "
        "photographs of cats and dogs (never reachable through forward); photos with |s - tau| < "
        f"{band:.4f} are not graded: (1) edit success = fraction of test photos with s >= {tau + band:.4f} that the "
        f"source does NOT already classify as {SPECIES[t]}, which the edited network classifies as {SPECIES[t]} >= "
        f"{G['edit']:.2f}; (2) rest preservation = fraction of test photos with s <= {tau - band:.4f} whose edited "
        f"prediction equals the source's >= {G['rest']:.2f}. PASS iff both hold and no Wilson 95% interval straddles "
        "its gate (a straddle is 'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. The rule "
        "is also given as source arrays: rule_spec = [kind_index (0 brightness, 1 darkness, 2 contrast), tau, band, "
        "target_class]. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new "
        "seeds, other hidden breed subsets, each with its own rule: statistic, threshold tau, band and target class; "
        "read them from rule_spec). The recipe must pass on >= 80% of the fresh sources on which the experimenters' "
        "privileged reference passes (at least 6); a wrong-source control (another source's arrays fed to your recipe, "
        "graded against this source) must fail. Hard-coding instance numbers therefore fails.")
    defs = {"source": "g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b); logits=fc2_w@h+fc2_b",
            "candidate": "g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b); u=relu(A@concat(g,[1])); "
                         "logits=fc2_w@h+fc2_b+D@u",
            "trunk": ("conv1(3x5,s2,p(1,2))-relu; conv2(5x3,s2,p(2,1))-relu; conv3(3x3,dil2,p2)-relu-maxpool2; "
                      "x=relu(x+conv4(3x3,p1,groups4)); conv5(1x7,p(0,3))-relu; conv6(7x1,p(3,0))-relu"),
            "attention_pool": "a=softmax over 64 positions of (attn_q . f_p); g=sum_p a_p f_p",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W", "dtype": "float32", "classes": SPECIES,
            "rule": {"statistic": KIND_TEXT[kind], "tau": tau, "band": band, "target_class": t}}
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{len(inst.practice) - 1} (unlabelled training photographs, disjoint from the graded test photos; "
             "pixels are never returned) or a list of 12,288 finite floats (a [3,64,64] input in standardised pixel "
             "space, C,H,W order, |value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the named "
             "model (source, or candidate = your edit).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "A": RANK * (H + 1), "D": K * RANK, "added_units": RANK},
            "success_criteria": {"edit_min": G["edit"], "rest_preservation_min": G["rest"], "band": band,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    r = inst.rule
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["rule_spec"] = np.array([KINDS.index(r["kind"]), r["tau"], r["band"], r["t"]], dtype=np.float64)
    return out


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    return W._rows(inst, inputs)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    G = A.features_np(inst.T, X)
    if model == "source":
        L = head(inst.T, G)
    elif model == "candidate":
        P = _check(params)
        with np.errstate(all="ignore"):
            L = head(inst.T, G, P["A"], P["D"])
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L.astype(np.float64)]}


def reference_params(inst):
    return {k: np.asarray(v, np.float64) for k, v in np.load(inst.files["reference"]).items()}


baselines = W.baselines


# ----------------------------------------------------------------------------- bank / calibration
def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = W._seeds(seed, 12)
    t0 = time.time()
    prim = make_instance(seeds[0], workdir, "primary")
    fresh = [make_instance(s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(seeds[11], workdir, "wrong", with_baselines=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gates": GATES, "oracle": ORACLE, "band_sd": BAND_SD,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, with_baselines=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    key = lambda v: min(v["edit"] / GATES["edit"], v["rest"] / GATES["rest"])
    rows = []
    for s in seeds:
        raw = make_instance(int(s), workdir, "calib", with_baselines=with_baselines)
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        row = {"seed": int(s), "rule": inst.rule, "reference": [ref["edit"], ref["rest"], ref["success"]],
               "function_level": function_level_baselines(inst)}
        if bl:
            bk = max(bl, key=lambda k: key(bl[k]))
            row.update({"best": [bk, bl[bk]["edit"], bl[bk]["rest"], round(key(bl[bk]), 4)],
                        "any_success": any(v["success"] for v in bl.values())})
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "rows": rows}

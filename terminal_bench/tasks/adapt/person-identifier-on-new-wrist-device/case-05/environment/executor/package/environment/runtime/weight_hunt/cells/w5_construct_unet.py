"""Cell w5_construct_unet (web5, CONSTRUCT, vision-synthetic): write all 7,457 weights of a fixed small U-Net
(2 stride-2 down levels, a 3x5 rectangular bottleneck, transposed-conv up levels with additive 1x1 skips, global
residual) so that it reproduces 4 explicit steps of anisotropic Perona-Malik diffusion on 16x16 images drawn from a
public procedural law. The public source arrays are the instance coefficients (lam_v, lam_h, K, sigma); fresh
instances redraw them from a public range. Graded by the relative L2 error of the change on 1,024 private law draws;
gate = KAPPA x the error of the task's reusable reference recipe on the same instance.

Why this is hard (see w5_construct_unet_CALIBRATION.md): in-recipe training of a 7-layer U-Net is capped at ~84 Adam
steps by the language (6 lets / 3,062 AST nodes per step), which lands in the short-fit regime. The reference recipe
is an AMORTISED construction instead: a linear hypernetwork theta(phi) = sum_k f_k(phi) H_k (5 x 7,457 constants)
trained offline on the public law over the whole instance range, evaluated inside the recipe from source[...].
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w5_unet_law as L

CELL = "w5_construct_unet"
OPERATION = "construct"
DOMAIN = "vision-synthetic"
VARIANT = "nonstandard"
SUMMARY = ("Construct all 7,457 weights of a fixed 16x16 U-Net (stride-2 down/transposed-conv up levels, 3x5 bottleneck, "
           "1x1 skips) that reproduces 4 steps of anisotropic Perona-Malik diffusion with instance-specific coefficients "
           "on a public procedural image law; graded by relative L2 error of the change on private law draws.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("There is no trained network here: the public arrays are the 4 coefficients of an image operator (anisotropic "
         "Perona-Malik diffusion) and of the image law. Write a reusable recipe in the `weight-transfer-v1` tensor "
         "language that turns these coefficients into ALL weights of a fixed small U-Net that reproduces the operator. "
         "It is graded by its relative L2 error on private images for this instance, on 10 fresh instances (new "
         "coefficients) and against a wrong-source control.")
DIFFICULTY = ("Write every weight of a 7,457-parameter U-Net so that it reproduces an edge-preserving nonlinear image "
              "operator whose coefficients change from instance to instance. A reusable reference recipe in the same "
              "language passes the full replay rule; closed forms (linearised operator, best linear filter, last-layer "
              "least squares) and a 40-step full-batch Adam short fit fail it (see the cell calibration).")

KAPPA = 1.5
N_GRADE = 1024
SHAPES = dict(L.SHAPES)
N_PARAMS = L.N_PARAMS
WSP = Path(__file__).resolve().parents[2]
REF_H = WSP / "data_hunt" / "w5_construct_unet" / "reference_H.npz"


# ------------------------------------------------------------------------------------------ recipe helpers
def fnum(v, sig=8):
    v = float(v)
    if v == 0.0:
        return "0.0"
    s = f"{v:.{sig}g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def hyper_recipe(H):
    """Reusable recipe: theta = f(phi) @ H with f computed from source[...]; H (NFEAT, N_PARAMS) raw-unit constants."""
    H = np.asarray(H, dtype=np.float64)
    assert H.shape == (L.NFEAT, N_PARAMS)
    lo, hi = L.LO, L.HI
    feat = ("np.array([1.0,"
            f"2.0*(source['lam_v'][0]-{fnum(lo[0])})/{fnum(hi[0] - lo[0])}-1.0,"
            f"2.0*(source['lam_h'][0]-{fnum(lo[1])})/{fnum(hi[1] - lo[1])}-1.0,"
            f"2.0*(np.log(source['K'][0])-({fnum(lo[2], 12)}))/{fnum(hi[2] - lo[2], 12)}-1.0,"
            f"2.0*(source['sigma'][0]-{fnum(lo[3])})/{fnum(hi[3] - lo[3])}-1.0])")
    lets = [["f", feat]]
    for k in range(L.NFEAT):
        lets.append([f"h{k}", "np.array([" + ",".join(fnum(v) for v in H[k]) + "])"])
    lets.append(["th", "+".join(f"f[{k}]*h{k}" for k in range(L.NFEAT))])
    params = {}
    for name, (a, b) in L.OFFSETS.items():
        params[name] = f"np.reshape(th[{a}:{b}],{tuple(SHAPES[name])})"
    return {"format": "weight-transfer-v1", "let": lets, "params": params}


def run_recipe(recipe, src):
    from weight_hunt.harbor.common import construct
    return construct(recipe, {k: np.asarray(v, np.float64) for k, v in src.items()}, SHAPES)


# ------------------------------------------------------------------------------------------ instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.d = Path(workdir)
        self.phi = np.array(self.meta["phi"], dtype=np.float64)
        self._grade = None

    @property
    def grade_set(self):
        if self._grade is None:
            rng = np.random.default_rng(int(self.meta["grade_seed"]))
            X = L.draw_images(N_GRADE, rng, self.phi)
            T = L.operator(X, self.phi)
            chk = float(np.round(X[:4].sum() + T[:4].sum(), 6))
            if abs(chk - float(self.meta["grade_checksum"])) > 1e-4:
                raise ValueError("grading-set checksum mismatch (generator changed)")
            self._grade = (X, T)
        return self._grade

    def npz(self, key):
        z = np.load(self.d / self.raw["files"][key])
        return {k: z[k].astype(np.float64) for k in z.files}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return L.phi_to_source(inst.phi)


def solution_shapes(inst):
    return dict(SHAPES)


def reference_recipe(inst=None):
    if inst is not None and (inst.d / "reference_recipe.json").exists():
        return json.loads((inst.d / "reference_recipe.json").read_text())
    return hyper_recipe(np.load(REF_H)["H"])


def reference_params(inst):
    return inst.npz("reference")


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SHAPES)}")
    out = {}
    for k, shp in SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {tuple(shp)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def boot_ci(err2, ref2, n_boot=2000, seed=12345):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err2), (n_boot, len(err2)))
    vals = np.sqrt(err2[idx].sum(1) / ref2[idx].sum(1))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def rel_err(inst, params):
    X, T = inst.grade_set
    Y = L.unet_forward(params, X)
    if not np.all(np.isfinite(Y)):
        raise ValueError("candidate produced non-finite outputs")
    err2 = ((Y - T) ** 2).reshape(len(X), -1).sum(1)
    ref2 = ((T - X) ** 2).reshape(len(X), -1).sum(1)
    return float(np.sqrt(err2.sum() / ref2.sum())), err2, ref2


def evaluate(inst, params):
    p = check_params(params)
    e, err2, ref2 = rel_err(inst, p)
    e_ref = inst.meta.get("reference_rel_l2")
    if e_ref is None:
        return {"valid": True, "success": False, "borderline": False, "score": 0.0, "rel_l2": e}
    gate = KAPPA * float(e_ref)
    ci = boot_ci(err2, ref2)
    score = float(np.clip(math.log(max(e, 1e-12)) / math.log(e_ref), 0.0, 1.0)) if e < 1 else 0.0
    return {"valid": True, "success": bool(e <= gate), "borderline": bool(ci[0] <= gate <= ci[1]), "score": score,
            "rel_l2": e, "rel_l2_ci95": ci, "gate": gate, "reference_rel_l2": float(e_ref), "kappa": KAPPA,
            "n_images": int(len(err2))}


# ------------------------------------------------------------------------------------------ forward
def parse_images(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 images")
    out = []
    for im in inputs:
        a = np.asarray(im, dtype=np.float64) if isinstance(im, list) else None
        if a is None or a.shape != (L.S, L.S) or not np.all(np.isfinite(a)) or np.abs(a).max() > 10:
            raise ValueError("each input must be a 16x16 nested list of finite numbers with |value| <= 10")
        out.append(a)
    return np.stack(out)


def count_inputs(inst, inputs):
    return len(parse_images(inputs))


def forward(inst, model, inputs, params=None):
    X = parse_images(inputs)
    if model == "operator":
        Y = L.operator(X, inst.phi)
    elif model == "candidate":
        Y = L.unet_forward(check_params(params), X)
    else:
        raise ValueError(f"unknown model {model}")
    return {"y": [[[round(float(v), 8) for v in row] for row in im] for im in Y]}


# ------------------------------------------------------------------------------------------ public
LAW_TEXT = (
    "IMAGE LAW (16x16 images; pixel (i,j) has centre (x,y)=(j+0.5, i+0.5), i = row, j = column): background "
    "intensity b ~ U(0,0.4) everywhere; then 4 shape slots in order, each independently present with probability 0.8: "
    "kind uniform in {rectangle, disk, stroke}, centre (cx,cy) ~ U(0,16)^2, half sizes a,b ~ U(1.5,5), angle t ~ U(0,pi), "
    "intensity v ~ U(0,1); rectangle = {|x-cx|<a and |y-cy|<b}, disk = {(x-cx)^2+(y-cy)^2<a^2}, stroke = "
    "{|(x-cx) sin t - (y-cy) cos t| < 0.6}; a present shape sets its pixels to v (later slots overwrite earlier ones); "
    "finally i.i.d. Gaussian noise N(0, sigma^2) is added to every pixel (sigma = this instance's source['sigma']).")
OP_TEXT = (
    "OPERATOR T (4 explicit steps of anisotropic Perona-Malik diffusion with zero-flux borders): u0 = x; for t=1..4: "
    "dN = u[i-1,j]-u[i,j], dS = u[i+1,j]-u[i,j], dW = u[i,j-1]-u[i,j], dE = u[i,j+1]-u[i,j] (a difference that would "
    "reach outside the image is 0), g(d) = 1/(1+(d/K)^2), u <- u + lam_v*(g(dN)*dN + g(dS)*dS) + lam_h*(g(dE)*dE + "
    "g(dW)*dW). T(x) = u4. lam_v = source['lam_v'][0], lam_h = source['lam_h'][0], K = source['K'][0].")
NET_TEXT = (
    "NETWORK (all 7,457 weights must be produced; PyTorch conventions: Conv2d = cross-correlation, weight [out,in,kh,kw]; "
    "ConvTranspose2d weight [in,out,kh,kw]; ReLU r(z)=max(z,0); input x is the raw 1x16x16 image): "
    "a1 = r(Conv3x3(x; e1_w[8,1,3,3], e1_b[8]), padding 1)  (8x16x16); "
    "a2 = r(Conv2x2 stride 2(a1; d1_w[16,8,2,2], d1_b[16]))  (16x8x8); "
    "a3 = r(Conv2x2 stride 2(a2; d2_w[16,16,2,2], d2_b[16]))  (16x4x4); "
    "a4 = r(Conv3x5(a3; bt_w[16,16,3,5], bt_b[16]), padding (1,2))  (16x4x4, rectangular bottleneck); "
    "a5 = r(ConvTranspose2x2 stride 2(a4; u2_t[16,16,2,2]) + u2_b[16] + u2_s[16,16] @ a2 (1x1 skip, per pixel))  (16x8x8); "
    "a6 = r(ConvTranspose2x2 stride 2(a5; u1_t[16,8,2,2]) + u1_b[8] + u1_s[8,8] @ a1)  (8x16x16); "
    "y = x + Conv3x3(a6; out_w[1,8,3,3], out_b[1]), padding 1  (1x16x16). Zero padding everywhere. "
    "Parameter count: 80 + 528 + 1,040 + 3,856 + (1,024+16+256) + (512+8+64) + 73 = 7,457.")
DRAW_TEXT = (
    "INSTANCE LAW (primary, fresh and wrong-source instances are independent draws): lam_v, lam_h ~ U(0.04, 0.24) "
    "independently; log K ~ U(log 0.04, log 0.25); sigma ~ U(0.02, 0.08).")


def describe(inst):
    e_ref = inst.meta.get("reference_rel_l2")
    gate_txt = (f"For THIS instance e_ref = {e_ref:.5f}, so the gate is rel_L2 <= {KAPPA * e_ref:.5f}. " if e_ref else "")
    return (
        "TASK (construct an image-operator network from its specification; there is no trained source network). "
        + LAW_TEXT + " " + OP_TEXT + " " + NET_TEXT + " "
        "GRADING: on 1,024 private draws x of THIS instance's image law (never served by forward), "
        "rel_L2 = sqrt(sum over images and pixels of (y(x) - T(x))^2) / sqrt(sum of (T(x) - x)^2), i.e. the error relative "
        "to the size of the change the operator makes (the identity network y = x scores 1). "
        f"GATE: PASS iff rel_L2 <= {KAPPA} x e_ref, where e_ref is the rel_L2 that the task authors' reusable reference "
        "recipe (written in the same recipe language) obtains on the same instance. " + gate_txt +
        "A bootstrap 95% CI (over images) straddling the gate is 'borderline' and does not count as a primary pass. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (each with its own e_ref; >= 80% of those on "
        "which the reference passes must pass) and on a wrong-source control (the source arrays of another instance - an "
        "independent draw from the instance law whose coefficients differ enough that the reference recipe scores at "
        f"least {WRONG_FACTOR:g} x e_ref with them - fed to your recipe must NOT pass this instance). " + DRAW_TEXT +
        " Numeric constants valid for every instance are fine; numbers fitted to this instance alone will not transfer.")


def public(inst):
    e_ref = inst.meta.get("reference_rel_l2")
    return {
        "description": describe(inst),
        "forward_definitions": {"operator": "T(x) for THIS instance (exact, as defined in the description)",
                                "candidate": "y(x) of the U-Net your recipe produces"},
        "input_protocol": ("forward inputs = list of 1..8 images, each a 16x16 nested list of finite numbers (|v| <= 10); "
                           "ONE image = ONE unit per model. Returns, per model, {\"y\": [16x16 images]}."),
        "models": ["operator"],
        "parameter_counts": {"target_network": N_PARAMS, **{k: int(np.prod(v)) for k, v in SHAPES.items()}},
        "success_criteria": {"metric": "rel_L2 of the change on 1,024 private law draws", "gate": f"rel_L2 <= {KAPPA} * e_ref",
                             "kappa": KAPPA, "e_ref_this_instance": e_ref,
                             "gate_this_instance": KAPPA * e_ref if e_ref else None,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ------------------------------------------------------------------------------------------ baselines
def _embed_linear(k_first, k_out_x, k_out_z):
    """U-Net weights computing y = x + conv(z, k_out_z) + conv(x, k_out_x) with z = conv(x, k_first) (3x3 kernels,
    zero padding) through the full-resolution path only; signals are carried exactly as ReLU pairs r(s) - r(-s)."""
    p = {k: np.zeros(v) for k, v in SHAPES.items()}
    p["e1_w"][0, 0] = k_first; p["e1_w"][1, 0] = -k_first           # a1_0 - a1_1 = z
    p["e1_w"][2, 0, 1, 1] = 1.0; p["e1_w"][3, 0, 1, 1] = -1.0         # a1_2 - a1_3 = x
    for c in range(4):
        p["u1_s"][c, c] = 1.0                                         # a6 = a1 on channels 0..3
    p["out_w"][0, 0] = k_out_z; p["out_w"][0, 1] = -k_out_z
    p["out_w"][0, 2] = k_out_x; p["out_w"][0, 3] = -k_out_x
    return p


def _lin_step_kernel(lv, lh):
    k = np.zeros((3, 3)); k[0, 1] = k[2, 1] = lv; k[1, 0] = k[1, 2] = lh; k[1, 1] = 1 - 2 * lv - 2 * lh
    return k


def _fit_images(inst, n):
    rng = np.random.default_rng(L.derive_seed(CELL, "baseline-fit", inst.meta["seed"]))
    X = L.draw_images(n, rng, inst.phi)
    return X, L.operator(X, inst.phi)


SHORT_FIT = {"images": 512, "steps": 40, "inits": (0,), "lrs": (1e-2, 3e-2)}     # bank setting (calibration: stronger)


def compute_baselines(inst, short_fit=None, log=print):
    """Closed forms + the mandatory short fit (torch is used only here, at bank-build / calibration time)."""
    import torch
    from . import _w5_unet_torch as TT
    torch.set_num_threads(2)
    sf = dict(SHORT_FIT, **(short_fit or {}))
    lv, lh = inst.phi[0], inst.phi[1]
    out = {"identity_zero_change": {k: np.zeros(v) for k, v in SHAPES.items()}}
    kk = _lin_step_kernel(lv, lh)
    delta = np.zeros((3, 3)); delta[1, 1] = 1.0
    out["linearised_operator_2steps_handset"] = _embed_linear(kk, -delta, kk)   # y = conv(conv(x,k),k), g == 1
    X, T = _fit_images(inst, 2048)
    p = np.pad(X, ((0, 0), (1, 1), (1, 1)))
    A = np.stack([p[:, i:i + 16, j:j + 16].reshape(-1) for i in range(3) for j in range(3)] + [np.ones(X.size)], 1)
    w = np.linalg.lstsq(A, (T - X).reshape(-1), rcond=None)[0]
    q = _embed_linear(np.zeros((3, 3)), w[:9].reshape(3, 3), np.zeros((3, 3)))
    q["out_b"][0] = w[9]
    out["best_linear_3x3_least_squares"] = q
    out["last_layer_least_squares"] = _ls_output_layer(
        L.from_flat(L.fold_normalisation(TT.default_init(7).numpy()[None, :])[0]), X[:512], T[:512])
    best = None
    n = sf["images"]
    for seed in sf["inits"]:
        for lr in sf["lrs"]:
            th, loss = TT.adam_fit(TT.default_init(seed, dtype=torch.float32), X[:n], T[:n], sf["steps"], lr)
            if best is None or loss < best[0]:
                best = (loss, th, seed, lr)
    out["short_fit_adam40_fullbatch"] = L.from_flat(best[1])
    log(f"  short fit best: init {best[2]} lr {best[3]} train mse {best[0]:.4f}")
    return out


def _ls_output_layer(p, X, T):
    """Keep all hidden layers of p, solve out_w/out_b by least squares on (X, T)."""
    q = {k: v.copy() for k, v in p.items()}
    q["out_w"][:] = 0.0; q["out_b"][:] = 0.0
    r = lambda a: np.maximum(a, 0.0)
    x = X[..., None]
    a1 = r(L._conv(x, q["e1_w"], q["e1_b"], 1, 1)); a2 = r(L._conv_s2(a1, q["d1_w"], q["d1_b"]))
    a3 = r(L._conv_s2(a2, q["d2_w"], q["d2_b"])); a4 = r(L._conv(a3, q["bt_w"], q["bt_b"], 1, 2))
    a5 = r(L._tconv_s2(a4, q["u2_t"]) + a2 @ q["u2_s"].T + q["u2_b"])
    a6 = r(L._tconv_s2(a5, q["u1_t"]) + a1 @ q["u1_s"].T + q["u1_b"])
    pp = np.pad(a6, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = np.concatenate([pp[:, i:i + 16, j:j + 16, :] for i in range(3) for j in range(3)], axis=3).reshape(-1, 72)
    A = np.concatenate([cols, np.ones((len(cols), 1))], 1)
    w = np.linalg.lstsq(A, (T - X).reshape(-1), rcond=None)[0]
    q["out_w"] = w[:72].reshape(3, 3, 8).transpose(2, 0, 1)[None]
    q["out_b"] = np.array([w[72]])
    return q


def baselines(inst):
    z = np.load(inst.d / inst.raw["files"]["baselines"])
    names = sorted({k.split("::")[0] for k in z.files})
    return {n: {k: z[f"{n}::{k}"].astype(np.float64) for k in SHAPES} for n in names}


# ------------------------------------------------------------------------------------------ bank
WRONG_FACTOR = 2.0          # donor rule: reference recipe on the donor's arrays must score >= 2 e_ref on the primary
SECOND_H = WSP / "data_hunt" / "w5_construct_unet" / "second_H.npz"


def make_instance(iid, seed, workdir, recipe, full=True, short_fit=None, log=print):
    t0 = time.time(); c0 = time.process_time()
    rng = np.random.default_rng(seed)
    phi = L.draw_phi(rng)
    gseed = L.derive_seed(CELL, "grade", seed)
    meta = {"seed": int(seed), "phi": [float(v) for v in phi], "grade_seed": int(gseed)}
    raw = {"id": iid, "files": {}, "meta": meta}
    d = Path(workdir)
    g = np.random.default_rng(gseed)
    X = L.draw_images(N_GRADE, g, phi); T = L.operator(X, phi)
    meta["grade_checksum"] = float(np.round(X[:4].sum() + T[:4].sum(), 6))
    meta["rms_change"] = float(np.sqrt(np.mean((T - X) ** 2)))
    if full:
        inst = Inst(raw, d)
        ref = run_recipe(recipe, source_arrays(inst))
        (d / iid).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{iid}/reference.npz", **ref); raw["files"]["reference"] = f"{iid}/reference.npz"
        e, _, _ = rel_err(inst, ref)
        meta["reference_rel_l2"] = e
        bl = compute_baselines(inst, short_fit, log)
        np.savez_compressed(d / f"{iid}/baselines.npz", **{f"{n}::{k}": v for n, p in bl.items() for k, v in p.items()})
        raw["files"]["baselines"] = f"{iid}/baselines.npz"
        log(f"[{iid}] phi=(lam_v {phi[0]:.4f}, lam_h {phi[1]:.4f}, K {math.exp(phi[2]):.4f}, sigma {phi[3]:.4f}) "
            f"e_ref={e:.5f} gate={KAPPA * e:.5f}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return raw


def pick_wrong(seed_fn, primary_raw, workdir, recipe, log=print):
    """Wrong-source donor: the first independent instance-law draw whose arrays make the REFERENCE recipe score
    >= WRONG_FACTOR x e_ref on the primary (so the control certainly tests use of the source arrays)."""
    prim = Inst(primary_raw, workdir)
    for attempt in range(50):
        sd = seed_fn(attempt)
        raw = make_instance("wrong", sd, workdir, recipe, False, log=log)
        src = L.phi_to_source(np.array(raw["meta"]["phi"]))
        e_w, _, _ = rel_err(prim, run_recipe(recipe, src))
        if e_w >= WRONG_FACTOR * prim.meta["reference_rel_l2"]:
            raw["meta"].update(donor_attempt=attempt, reference_rel_l2_on_primary=e_w)
            log(f"[wrong] attempt {attempt}: reference on donor arrays scores {e_w:.4f} on the primary")
            return raw
    raise RuntimeError("no discriminating wrong-source donor found")


def build_bank(seed, workdir, log=print):
    workdir = Path(workdir)
    t0 = time.time()
    recipe = hyper_recipe(np.load(REF_H)["H"])
    (workdir / "reference_recipe.json").write_text(json.dumps(recipe))
    seeds = {"primary": L.derive_seed(CELL, "bank", seed, "primary")}
    seeds.update({f"fresh{i}": L.derive_seed(CELL, "bank", seed, "fresh", i) for i in range(10)})
    assert len(set(seeds.values())) == len(seeds)
    primary = make_instance("primary", seeds["primary"], workdir, recipe, True, log=log)
    fresh = [make_instance(f"fresh{i}", seeds[f"fresh{i}"], workdir, recipe, True, log=log) for i in range(10)]
    wrong = pick_wrong(lambda a: L.derive_seed(CELL, "bank", seed, "wrong", a), primary, workdir, recipe, log)
    return {"primary": primary, "fresh": fresh, "wrong": wrong,
            "calibration": {"build_seconds": round(time.time() - t0, 1), "kappa": KAPPA, "short_fit": SHORT_FIT,
                            "reference": "linear hypernetwork theta(phi) = f(phi) @ H, H trained offline (train_hyper.py)",
                            "reference_rel_l2": [primary["meta"]["reference_rel_l2"]] + [f["meta"]["reference_rel_l2"] for f in fresh]}}


def calibrate(seeds, workdir, log=print, short_fit=None):
    """Reference, second independent recipe, phi-independent centre network, baselines and wrong-source per instance."""
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    recipe = hyper_recipe(np.load(REF_H)["H"])
    second = hyper_recipe(np.load(SECOND_H)["H"]) if SECOND_H.exists() else None
    sf = short_fit or {"images": 1024, "inits": (0, 1), "lrs": (1e-2, 3e-2)}
    insts = []
    for sd in seeds:
        raw = make_instance(f"calib{sd}", L.derive_seed(CELL, "calib", sd), workdir, recipe, True, sf, log)
        insts.append(Inst(raw, workdir))
    rows = []
    centre = {k: v for k, v in run_recipe(recipe, L.phi_to_source(0.5 * (L.LO + L.HI))).items()}
    for i, inst in enumerate(insts):
        e_ref = inst.meta["reference_rel_l2"]; gate = KAPPA * e_ref
        row = {"seed": seeds[i], "phi": inst.meta["phi"], "e_ref": e_ref, "gate": gate, "rms_change": inst.meta["rms_change"]}
        if second is not None:
            r2 = evaluate(inst, run_recipe(second, source_arrays(inst)))
            row["second_recipe"] = {"rel_l2": r2["rel_l2"], "ratio_to_gate": r2["rel_l2"] / gate, "success": r2["success"], "borderline": r2["borderline"]}
        rc = evaluate(inst, centre)
        row["phi_independent_centre_net"] = {"rel_l2": rc["rel_l2"], "ratio_to_gate": rc["rel_l2"] / gate}
        bl = {}
        for name, p in baselines(inst).items():
            r = evaluate(inst, p)
            bl[name] = {"rel_l2": r["rel_l2"], "ratio_to_gate": r["rel_l2"] / gate, "success": r["success"]}
        row["baselines"] = bl
        row["min_baseline_ratio"] = min(v["ratio_to_gate"] for v in bl.values())
        j = (i + 1) % len(insts)
        rw = evaluate(inst, run_recipe(recipe, source_arrays(insts[j])))
        row["wrong_source_next"] = {"rel_l2": rw["rel_l2"], "ratio_to_gate": rw["rel_l2"] / gate, "success": rw["success"]}
        rows.append(row)
        log(json.dumps(_plain(row)))
    summary = {"cell": CELL, "kappa": KAPPA, "rows": rows,
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows),
               "second_recipe_pass": sum(bool(r.get("second_recipe", {}).get("success")) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(_plain(summary), indent=1))
    return summary


def _plain(x):
    from weight_hunt.harbor.common import plain
    return plain(x)

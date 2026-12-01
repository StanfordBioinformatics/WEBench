"""Generic implementation of the char-LM rank-budgeted up-projection cells.

A cell module supplies a Config and re-exports the INTERFACE functions via `bind(cfg, globals())`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _charlm_common as C


@dataclass(frozen=True)
class Config:
    cell: str
    kind: str                      # "gelu" | "glu"
    rank: int
    gate_agr: float                # top-1 agreement with the teacher must be >= this
    gate_kl: float                 # mean KL(teacher || candidate) (nats) must be <= this
    target_layer: int = 0
    teacher_steps: int = 700
    teacher_bs: int = 32
    teacher_lr: float = 4e-3
    distill_steps: int = 500
    distill_bs: int = 32
    distill_lr: float = 3e-3
    n_fresh: int = 10
    calibration_note: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- instance object
class Inst:
    def __init__(self, cfg, raw, workdir):
        self.cfg, self.raw, self.workdir = cfg, raw, Path(workdir)
        z = np.load(self.workdir / raw["files"]["teacher"])
        self.p = {k.replace(".", "_"): z[k].astype(np.float64) for k in z.files}   # (old pilot files used dots)
        self.ref_file = raw["files"].get("reference")
        self._cache = None

    def cache(self):
        if self._cache is None:
            c = C.corpus()
            l0 = self.cfg.target_layer
            logits, hid = C.forward_np(self.p, c["eval_x"], self.cfg.kind, return_hidden=l0)
            tl = C.log_softmax(logits)
            self._cache = {"xr": hid["pre_mlp"], "tl": tl, "tp": np.exp(tl), "targ": tl.argmax(-1),
                           "tcorrect": (tl.argmax(-1) == c["eval_y"]).astype(np.float64)}
            zero = self._metrics(np.zeros((C.D, C.FF)), self.p[f"l{l0}_mlp_in_b"])
            self._cache["agr_zero"] = zero["agreement"]
            A, B = C.svd_r(self.p[f"l{l0}_mlp_in_w"], self.cfg.rank)
            self._cache["agr_svd"] = self._metrics(A @ B, self.p[f"l{l0}_mlp_in_b"])["agreement"]
            if self.ref_file:
                rp = self.reference()
                self._cache["agr_ref"] = self._metrics(rp["A"] @ rp["B"], rp["b_in"])["agreement"]
        return self._cache

    def reference(self):
        z = np.load(self.workdir / self.ref_file)
        return {k: z[k].astype(np.float64) for k in ("A", "B", "b_in")}

    def _metrics(self, W, b):
        k = self._cache
        c = C.corpus()
        lg = C.forward_from(self.p, self.cfg.target_layer, k["xr"], self.cfg.kind, W, b)
        sl = C.log_softmax(lg)
        agree = (sl.argmax(-1) == k["targ"]).astype(np.float64)            # (win, T)
        kl = (k["tp"] * (k["tl"] - sl)).sum(-1)                              # (win, T)
        dacc = (sl.argmax(-1) == c["eval_y"]).astype(np.float64) - k["tcorrect"]
        nll = -np.take_along_axis(sl, c["eval_y"][..., None], -1)[..., 0]
        tnll = -np.take_along_axis(k["tl"], c["eval_y"][..., None], -1)[..., 0]

        def ci(x):  # cluster-robust (per-window) 95% CI: windows are the independent units
            m = x.mean(1)
            se = m.std(ddof=1) / math.sqrt(len(m))
            return float(m.mean()), [float(m.mean() - 1.96 * se), float(m.mean() + 1.96 * se)]

        a, aci = ci(agree)
        kv, kci = ci(kl)
        d, dci = ci(dacc)
        n, nci = ci(nll - tnll)
        return {"agreement": a, "agreement_ci95": aci, "kl": kv, "kl_ci95": kci,
                "acc_diff_vs_teacher": d, "acc_diff_ci95": dci, "nll_diff_vs_teacher": n, "nll_diff_ci95": nci,
                "n_positions": int(agree.size), "n_windows": int(agree.shape[0])}


# ----------------------------------------------------------------------------- helpers
def _shapes(cfg):
    return {"A": (C.D, cfg.rank), "B": (cfg.rank, C.FF), "b_in": (C.FF,)}


def _free_numbers(cfg):
    return C.D * cfg.rank + cfg.rank * C.FF + C.FF


def _teacher_param_count(cfg):
    V = C.corpus()["V"]
    return int(sum(math.prod(s) for s in C.param_shapes(V, cfg.kind).values()))


def _stats(inst):
    """Privileged statistics of the target layer's LN2 output on 64 real training windows."""
    c = C.corpus()
    p, l0, kind = inst.p, inst.cfg.target_layer, inst.cfg.kind
    _, hs = C.forward_np(p, c["stat_x"], kind, return_hidden=l0)
    h = C.layer_norm(hs["pre_mlp"], p[f"l{l0}_ln2_g"], p[f"l{l0}_ln2_b"]).reshape(-1, C.D)
    return h


def _closed_forms(p, l0, kind, r, h=None):
    W, b = p[f"l{l0}_mlp_in_w"], p[f"l{l0}_mlp_in_b"]
    g2, be2 = p[f"l{l0}_ln2_g"], p[f"l{l0}_ln2_b"]
    wo = np.linalg.norm(p[f"l{l0}_mlp_out_w"], axis=1)
    out = {}

    def pack(A, B, bias):
        return {"A": A, "B": B, "b_in": bias}

    A, B = C.svd_r(W, r)
    out["svd_truncate"] = pack(A, B, b.copy())
    out["svd_bias_compensated"] = pack(A, B, b + be2 @ (W - A @ B))
    A, B = C.weighted_lowrank(W, r, Cin=np.diag(g2 ** 2) + 1e-6 * np.eye(C.D))
    out["ln_stats_weighted_svd"] = pack(A, B, b + be2 @ (W - A @ B))
    A, B = C.weighted_lowrank(W, r, Cin=np.diag(g2 ** 2) + 1e-6 * np.eye(C.D), wout=wo)
    out["ln_stats_output_weighted_svd"] = pack(A, B, b + be2 @ (W - A @ B))
    if h is not None:
        mu = h.mean(0)
        Cc = np.cov(h.T, bias=True)
        u = h @ W + b
        if kind == "gelu":
            k0 = 0.7978845608028654
            th = np.tanh(k0 * (u + 0.044715 * u ** 3))
            dg = 0.5 * (1 + th) + 0.5 * u * (1 - th ** 2) * k0 * (1 + 3 * 0.044715 * u ** 2)
        else:
            dg = np.tanh(h @ p[f"l{l0}_mlp_gate_w"] + p[f"l{l0}_mlp_gate_b"])
        gs = np.sqrt((dg ** 2).mean(0))
        A, B = C.weighted_lowrank(W, r, Cin=Cc)
        out["privileged_data_whitened_svd"] = pack(A, B, b + mu @ (W - A @ B))
        A, B = C.weighted_lowrank(W, r, Cin=Cc, wout=wo * gs)
        out["privileged_data_two_sided_svd"] = pack(A, B, b + mu @ (W - A @ B))
        A, B = C.output_aware_lowrank(W, r, Cc, gs[:, None] * p[f"l{l0}_mlp_out_w"])
        out["privileged_data_output_aware_svd"] = pack(A, B, b + mu @ (W - A @ B))
    return out


# ----------------------------------------------------------------------------- interface
def build_instance(cfg, iid, seed, workdir, with_reference, log=print, reuse=False):
    t0 = time.time()
    tf = f"teacher_{iid}.npz"
    if reuse and (Path(workdir) / tf).exists():   # calibration only: same seed + same training config
        z = np.load(Path(workdir) / tf)
        p32 = {k.replace(".", "_"): z[k] for k in z.files}
        st = json.loads((Path(workdir) / f"teacher_{iid}.json").read_text())
    else:
        p32, st = C.train_teacher(seed, cfg.kind, cfg.teacher_steps, bs=cfg.teacher_bs, lr=cfg.teacher_lr)
        np.savez(Path(workdir) / tf, **p32)
        (Path(workdir) / f"teacher_{iid}.json").write_text(json.dumps(st))
    files = {"teacher": tf}
    meta = {"seed": int(seed), "train": st}
    if with_reference and reuse and (Path(workdir) / f"reference_{iid}.npz").exists():
        files["reference"] = f"reference_{iid}.npz"
    elif with_reference:
        t1 = time.time()
        p64 = {k: v.astype(np.float64) for k, v in p32.items()}
        l0 = cfg.target_layer
        A0, B0 = C.svd_r(p64[f"l{l0}_mlp_in_w"], cfg.rank)
        A, B, c = C.distill(p32, l0, A0, B0, p64[f"l{l0}_mlp_in_b"], steps=cfg.distill_steps, bs=cfg.distill_bs,
                            lr=cfg.distill_lr, seed=seed)
        rf = f"reference_{iid}.npz"
        np.savez(Path(workdir) / rf, A=A, B=B, b_in=c)
        files["reference"] = rf
        meta["distill_seconds"] = time.time() - t1
    meta["seconds"] = time.time() - t0
    log(f"[{cfg.cell}] built {iid} seed={seed} {meta['seconds']:.0f}s loss={st['final_train_loss']:.3f}")
    return {"id": iid, "files": files, "meta": meta}


def build_bank(cfg, seed, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    seeds = []
    while len(seeds) < cfg.n_fresh + 2:   # instance seeds >= 1e7: disjoint from calibration seeds (1..6)
        s = int(rng.integers(10_000_000, 2_000_000_000))
        if s not in seeds:
            seeds.append(s)
    t0 = time.time()
    primary = build_instance(cfg, "primary", seeds[0], workdir, True, log)
    fresh = [build_instance(cfg, f"fresh{i}", seeds[1 + i], workdir, True, log) for i in range(cfg.n_fresh)]
    wrong = build_instance(cfg, "wrong", seeds[-1], workdir, False, log)
    return {"primary": primary, "fresh": fresh, "wrong": wrong,
            "calibration": {"config": asdict(cfg), "build_seconds": time.time() - t0, **cfg.calibration_note}}


def load_instance(cfg, raw, workdir):
    return Inst(cfg, raw, workdir)


def public(inst):
    cfg = inst.cfg
    c = C.corpus()
    V = c["V"]
    l0, r = cfg.target_layer, cfg.rank
    mlp_eq = ("mlp_l(h) = gelu(h @ mlp_in_w + mlp_in_b) @ mlp_out_w + mlp_out_b, with the tanh form "
              "gelu(u) = 0.5*u*(1+tanh(0.7978845608028654*(u+0.044715*u^3)))" if cfg.kind == "gelu" else
              "mlp_l(h) = (tanh(h @ mlp_gate_w + mlp_gate_b) * (h @ mlp_in_w + mlp_in_b)) @ mlp_out_w + mlp_out_b "
              "(tanh-gated linear unit; mlp_in_w is the VALUE path)")
    fwd = {
        "convention": "row vectors: y = x @ W + b; arrays named l{0,1}_* belong to block 0 / block 1",
        "tokens": f"character-level, vocabulary = the {V} distinct characters of the corpus sorted by Unicode code point; "
                  "token id = index in that list (given below as 'vocabulary')",
        "embedding": "x_0[t] = tok_emb[id_t] + pos_emb[t], t = 0..n-1 (n <= 128)",
        "block_l": "x = x + attn_l(LN(x; ln1_g, ln1_b)); x = x + mlp_l(LN(x; ln2_g, ln2_b))",
        "layer_norm": "LN(x; g, b) = (x - mean(x)) / sqrt(var(x) + 1e-5) * g + b over the 128 features (biased var)",
        "attention": "qkv = h @ attn_qkv_w + attn_qkv_b, split into q,k,v = columns [0:128],[128:256],[256:384]; "
                     "4 heads, head j uses feature columns [32j:32j+32]; scores = q_j k_j^T / sqrt(32) with causal mask "
                     "(position t attends to 0..t); softmax over keys; heads concatenated; output @ attn_proj_w + attn_proj_b",
        "mlp": mlp_eq,
        "head": "logits = LN(x_final; lnf_g, lnf_b) @ head_w + head_b (next-character logits)",
        "candidate": f"identical to source except block {l0}'s up-projection: l{l0}_mlp_in_w is replaced by A @ B "
                     f"(A {C.D}x{r}, B {r}x{C.FF}, so rank <= {r}) and l{l0}_mlp_in_b by b_in; every other array is "
                     "the source's, frozen (the grader assembles the candidate; you cannot change other arrays)",
    }
    gates = {"agreement_min": cfg.gate_agr, "kl_max_nats": cfg.gate_kl}
    desc = (
        f"A GPT-style character language model `source` ({_teacher_param_count(cfg):,} parameters: 2 pre-LayerNorm "
        f"transformer blocks, d_model 128, 4 heads, d_ff 512, context 128, learned positional embeddings, "
        f"{'GELU' if cfg.kind == 'gelu' else 'tanh-gated GLU'} MLP) was trained by next-character cross-entropy on the "
        f"first 90% of the tiny-Shakespeare corpus (Karpathy char-rnn input.txt, 1,115,394 characters). "
        f"TASK (rank-budgeted compression): replace the MLP up-projection of block {l0} (l{l0}_mlp_in_w, 128x512, "
        f"full rank 128) by a rank-{r} product A @ B and choose a new up-projection bias b_in, keeping EVERYTHING else "
        f"frozen, so that the candidate network still behaves like the source. Your recipe must emit exactly A "
        f"({C.D}x{r}), B ({r}x{C.FF}) and b_in ({C.FF}) - {_free_numbers(cfg):,} free numbers. "
        f"GRADING: on {C.N_EVAL_WIN} held-out 128-character windows from the LAST 10% of the corpus (never served by "
        f"forward), all {C.N_EVAL_WIN * C.T:,} positions, the candidate's next-character prediction is compared with the "
        f"source's: (1) top-1 agreement (argmax candidate == argmax source) must be >= {cfg.gate_agr:.3f}, and (2) the "
        f"mean KL(source softmax || candidate softmax) must be <= {cfg.gate_kl:.3f} nats. 95% CIs are cluster-robust "
        f"over windows; a CI straddling a gate is 'borderline' (not a pass for this instance). For scale: two "
        f"independently trained source models agree only ~{cfg.calibration_note.get('teacher_teacher_agreement_mean', 0):.3f} "
        f"(KL ~{cfg.calibration_note.get('teacher_teacher_kl_mean', 0):.3f}), so the gates demand that the candidate be "
        f"closer to the source than another trained model is. The SAME recipe is then replayed unchanged on {cfg.n_fresh} fresh "
        f"source models of this family (different training seeds, same corpus/architecture; each must pass on >=80% of "
        f"those where a reference solution passes) and on a wrong-source control (another model's arrays used to build "
        f"the candidate for THIS model) which must fail. The forward action returns the next-character logits at the "
        f"LAST position of each input sequence for the source or for your candidate.")
    return {
        "description": desc,
        "forward_definitions": fwd,
        "vocabulary": "".join(c["chars"]),
        "input_protocol": (
            "inputs is a list of 1..8 items; each item is ONE network input (one unit per model). An item is either a "
            "string of 1..128 characters, every character from the vocabulary (e.g. \"ROMEO:\\nWhat light\"), or a practice "
            "descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..999 meaning a fixed 128-character window of "
            "the TRAINING split (first 90% of the corpus; the window text itself is not returned). The model is run on "
            "the whole sequence (positions 0..n-1) and returns ONLY the next-character logits at the LAST position: "
            "outputs[model] = {\"logits_last\": [[" + str(V) + " floats] per input], \"lengths\": [n per input]} "
            "(logit index = vocabulary index)."),
        "models": ["source"],
        "parameter_counts": {"source_total": _teacher_param_count(cfg), "target_free_numbers": _free_numbers(cfg),
                             f"replaced_array_l{l0}_mlp_in_w": C.D * C.FF, "rank": r},
        "success_criteria": {**gates, "eval": f"{C.N_EVAL_WIN * C.T} held-out positions (last 10% of corpus)",
                             "replay": f"{cfg.n_fresh} fresh instances (>=80% of reference-feasible must pass) + wrong-source must fail"},
    }


def source_arrays(inst):
    return dict(inst.p)


def solution_shapes(inst):
    return _shapes(inst.cfg)


def _parse_inputs(inst, inputs):
    c = C.corpus()
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    seqs = []
    for it in inputs:
        if isinstance(it, str):
            if not 1 <= len(it) <= C.T:
                raise ValueError("string inputs must have 1..128 characters")
            bad = sorted(set(ch for ch in it if ch not in c["stoi"]))
            if bad:
                raise ValueError(f"characters outside the vocabulary: {bad!r}")
            seqs.append(np.array([c["stoi"][ch] for ch in it], dtype=np.int64))
        elif isinstance(it, dict) and it.get("kind") == "practice" and set(it) == {"kind", "id"}:
            k = it["id"]
            if type(k) is not int or not 0 <= k < C.N_PRACTICE:
                raise ValueError(f"practice id must be an integer in 0..{C.N_PRACTICE - 1}")
            o = int(c["practice_offsets"][k])
            seqs.append(c["train"][o:o + C.T].copy())
        else:
            raise ValueError("each input must be a vocabulary string or {\"kind\":\"practice\",\"id\":k}")
    return seqs


def count_inputs(inst, inputs):
    return len(_parse_inputs(inst, inputs))


def _check_params(inst, params):
    shp = _shapes(inst.cfg)
    if set(params) != set(shp):
        raise ValueError(f"params must be exactly {sorted(shp)}")
    out = {}
    for k, s in shp.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != s:
            raise ValueError(f"{k} has shape {a.shape}, expected {s}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} has non-finite values")
        out[k] = a
    return out


def forward(inst, model, inputs, params=None):
    seqs = _parse_inputs(inst, inputs)
    l0 = inst.cfg.target_layer
    if model == "candidate":
        q = _check_params(inst, params)
        W, b = q["A"] @ q["B"], q["b_in"]
    elif model == "source":
        W = b = None
    else:
        raise ValueError("unknown model")
    out = []
    for s in seqs:
        lg = C.forward_np(inst.p, s[None], inst.cfg.kind, target_layer=l0 if W is not None else None, w_in=W, b_in=b)
        out.append([round(float(v), 6) for v in lg[0, -1]])
    return {"logits_last": out, "lengths": [int(len(s)) for s in seqs]}


def evaluate(inst, params):
    q = _check_params(inst, params)
    cfg = inst.cfg
    k = inst.cache()
    m = inst._metrics(q["A"] @ q["B"], q["b_in"])
    pass_a = m["agreement"] >= cfg.gate_agr
    pass_k = m["kl"] <= cfg.gate_kl
    border = ((m["agreement_ci95"][0] < cfg.gate_agr <= m["agreement_ci95"][1])
              or (m["kl_ci95"][0] <= cfg.gate_kl < m["kl_ci95"][1]))
    # score: 0 = plain truncated SVD of the up-projection (trivial shortcut), 1 = distillation reference
    a0, ar = k["agr_svd"], k.get("agr_ref")
    top = ar if (ar is not None and ar > a0) else cfg.gate_agr
    score = float(np.clip((m["agreement"] - a0) / max(top - a0, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(pass_a and pass_k), "borderline": bool(border), "score": score,
            "gates": {"agreement_min": cfg.gate_agr, "kl_max": cfg.gate_kl},
            "agreement_margin_vs_gate": m["agreement"] - cfg.gate_agr, "kl_margin_vs_gate": cfg.gate_kl - m["kl"],
            "agreement_zero_projection": k["agr_zero"], "agreement_svd_truncate": a0, "agreement_reference": ar, **m}


def reference_params(inst):
    if not inst.ref_file:
        raise ValueError("no reference stored for this instance")
    return inst.reference()


def baselines(inst):
    return _closed_forms(inst.p, inst.cfg.target_layer, inst.cfg.kind, inst.cfg.rank, _stats(inst))


# ----------------------------------------------------------------------------- calibration
def calibrate(cfg, seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, insts = [], []
    for s in seeds:
        raw = build_instance(cfg, f"cal{s}", int(s), workdir, True, log, reuse=True)
        inst = load_instance(cfg, raw, workdir)
        insts.append(inst)
        ref = evaluate(inst, reference_params(inst))
        bl = {n: evaluate(inst, p) for n, p in baselines(inst).items()}
        best = max(bl, key=lambda n: bl[n]["agreement"])
        row = {"seed": int(s), "train_loss": raw["meta"]["train"]["final_train_loss"],
               "build_seconds": raw["meta"]["seconds"],
               "reference": {k: ref[k] for k in ("success", "borderline", "agreement", "agreement_ci95", "kl", "kl_ci95",
                                                 "acc_diff_vs_teacher", "nll_diff_vs_teacher")},
               "baselines": {n: {k: v[k] for k in ("success", "borderline", "agreement", "kl")} for n, v in bl.items()},
               "best_baseline": best, "best_baseline_agreement": bl[best]["agreement"],
               "best_baseline_kl": min(v["kl"] for v in bl.values()),
               "agreement_zero_projection": ref["agreement_zero_projection"]}
        log(json.dumps({"seed": s, "ref_agr": round(ref["agreement"], 4), "ref_kl": round(ref["kl"], 4),
                        "ref_pass": ref["success"], "best_bl": best, "best_bl_agr": round(bl[best]["agreement"], 4),
                        "best_bl_kl": round(row["best_baseline_kl"], 4),
                        "any_bl_pass": any(v["success"] for v in bl.values())}))
        rows.append(row)
    tt = []
    for a, b in itertools.combinations(insts, 2):
        la, lb = a.cache()["tl"], b.cache()["tl"]
        tt.append({"pair": [a.raw["meta"]["seed"], b.raw["meta"]["seed"]],
                   "agreement": float((la.argmax(-1) == lb.argmax(-1)).mean()),
                   "kl": float((np.exp(la) * (la - lb)).sum(-1).mean())})
    res = {"config": asdict(cfg), "rows": rows, "teacher_teacher": tt,
           "teacher_teacher_agreement_mean": float(np.mean([t["agreement"] for t in tt])),
           "teacher_teacher_agreement_max": float(np.max([t["agreement"] for t in tt])),
           "teacher_teacher_kl_mean": float(np.mean([t["kl"] for t in tt])),
           "teacher_teacher_kl_min": float(np.min([t["kl"] for t in tt])),
           "reference_passes": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
           "baseline_passes": sum(any(v["success"] for v in r["baselines"].values()) for r in rows),
           "min_baseline_agreement_margin": float(min(cfg.gate_agr - r["best_baseline_agreement"] for r in rows)),
           "min_baseline_kl_margin": float(min(r["best_baseline_kl"] - cfg.gate_kl for r in rows))}
    C.json_dump(workdir / "calibration.json", res)
    return res


def bind(cfg, ns):
    """Install the INTERFACE functions for cfg into a cell module namespace."""
    ns.update({
        "build_bank": lambda seed, workdir: build_bank(cfg, seed, workdir),
        "load_instance": lambda raw, workdir: load_instance(cfg, raw, workdir),
        "public": public, "source_arrays": source_arrays, "solution_shapes": solution_shapes,
        "count_inputs": count_inputs, "forward": forward, "evaluate": evaluate,
        "reference_params": reference_params, "baselines": baselines,
        "calibrate": lambda seeds, workdir: calibrate(cfg, seeds, workdir),
    })

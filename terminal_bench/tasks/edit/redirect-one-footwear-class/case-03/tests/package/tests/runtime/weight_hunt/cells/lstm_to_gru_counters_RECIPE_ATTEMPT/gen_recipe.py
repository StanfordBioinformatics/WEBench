"""Generator: reusable weight-transfer-v1 recipe for lstm_to_gru_counters.
Method: in-recipe teacher simulation (hash-RNG token sequences from input_freq) -> GRU with M diagonal switched-linear
memory units + K feature units (z=0, read memory, r-gated on the rare token) -> closed-loop Gauss-Newton on per-step
outputs with exact memory sensitivities via parallel (Hillis-Steele) scans, multi-damping candidate selection."""
import numpy as np
from dsl import Builder
from blocks import gen_tokens, lstm_prep, teacher_sim

def lg(p):
    return float(np.log(p / (1 - p)))

def scan_elem(R, A, C, T, tax, nd_A, nd_C, prefix, per=2):
    """Elementwise inclusive scan x_t = A_t x_{t-1} + C_t along time axis `tax`. A broadcastable to C.
    nd_*: number of dims. Returns let name of final [A, C]."""
    def sl(nd, s):
        idx = [":"] * nd; idx[tax] = f":{T - s}"; return "[" + ", ".join(idx) + "]"
    def pw(nd, s):
        w = ["(0, 0)"] * nd; w[tax] = f"({s}, 0)"; return "(" + ", ".join(w) + ")"
    s = 1; curA, curC = A, C; k = 0; last = None
    while s < T:
        Ae, Ce = curA, curC
        for _ in range(per):
            if s >= T:
                break
            Ash = f"np.pad(({Ae}){sl(nd_A, s)}, {pw(nd_A, s)}, constant_values=1.0)"
            Csh = f"np.pad(({Ce}){sl(nd_C, s)}, {pw(nd_C, s)})"
            Ae, Ce = f"(({Ae}) * {Ash})", f"(({Ae}) * {Csh} + ({Ce}))"
            s *= 2
        last = R.let(f"[{Ae}, {Ce}]", f"{prefix}{k}")
        curA, curC = f"{last}[0]", f"{last}[1]"
        k += 1
    return f"{last}[1]"

def build(source, shapes, B=128, T=256, M=4, NIT=15, sub=16, lams=(1e-2, 1e-1, 1.0, 10.0), eager=True, seed=0):
    R = Builder(source, shapes, eager=eager)
    K = 32 - M
    P = 16 * M + (M + K + 1) + 8 * K + K * M
    BT = B * T
    rng = np.random.default_rng(seed)   # instance-independent constants only
    # ---------------- data + teacher
    gen_tokens(R, B, T)
    lstm_prep(R)
    teacher_sim(R, "X", B, T, per=2)
    R.let(f"np.transpose(np.reshape(X, ({T}, {B}, 8)), (1, 0, 2))", "XB")       # (B,T,8)
    R.let(f"np.reshape(XB, ({BT}, 8))", "X2")
    R.let("np.transpose(YL)", "YB")                                             # (B,T)
    # ---------------- token groups from input_freq (family structure: two equal-frequency pairs + rare token)
    R.let("np.where(np.abs(frq - 0.12) < 0.005, 1.0, 0.0)", "fA")
    R.let("np.where(np.abs(frq - 0.08) < 0.005, 1.0, 0.0)", "fB")
    R.let("np.where(frq < 0.05, 1.0, 0.0)", "fR")
    R.let("np.where(np.reshape(np.arange(8), (8, 1)) <= np.reshape(np.arange(8), (1, 8)), 1.0, 0.0)", "TRI")
    R.let("fA * np.where(np.reshape(np.reshape(fA, (1, 8)) @ TRI, (8,)) < 1.5, 1.0, -1.0)", "sA")
    R.let("fB * np.where(np.reshape(np.reshape(fB, (1, 8)) @ TRI, (8,)) < 1.5, 1.0, -1.0)", "sB")
    R.let("1.0 - fR", "rg")
    # ---------------- init params
    dec = [0.965, 0.993, 0.5, 0.8, 0.9, 0.3, 0.7, 0.95][:M]
    rows_za = [f"np.full((8,), {lg(dec[j])}) * (1.0 - fR) - 30.0 * fR" if j < 2 else f"np.full((8,), {lg(dec[j])})" for j in range(M)]
    R.let("np.stack([" + ", ".join(rows_za) + "], axis=0)", "za0")
    unr = 0.3 * rng.standard_normal((M, 8))
    rows_un = ["sA", "sB"] + [f"np.array({unr[j].tolist()})" for j in range(2, M)]
    R.let("np.stack([" + ", ".join(rows_un) + "], axis=0)", "un0")
    # memory trajectory for scale
    R.let(f"0.5 * np.tanh(0.5 * np.reshape(X2 @ np.transpose(za0), ({B}, {T}, {M}))) + 0.5", "a0")
    R.let(f"(1.0 - a0) * np.tanh(np.reshape(X2 @ np.transpose(un0), ({B}, {T}, {M})))", "c0")
    m0 = scan_elem(R, "a0", "c0", T, 1, 3, 3, "s0_")
    R.let(f"np.std(np.reshape({m0}, ({BT}, {M})), axis=0) + 1e-6", "msd")
    V = rng.standard_normal((K, M)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    beta = rng.uniform(-1.5, 1.5, K)
    R.let(f"1.5 * np.array({V.tolist()}) / np.reshape(msd, (1, {M}))", "Uf0")
    R.let("Uf0 * np.reshape(np.mean(0.5 * np.tanh(0.5 * za0) + 0.5, axis=1), (1, " + str(M) + "))", "Un0")
    R.let(f"Uf0 @ ((0.5 - 0.5 * np.tanh(0.5 * za0)) * np.tanh(un0)) + np.reshape(np.array({beta.tolist()}), ({K}, 1))", "Wn0")
    # features + LS readout
    R.let(f"np.concatenate([np.zeros(({B}, 1, {M})), ({m0})[:, :{T-1}]], axis=1)", "mp0")
    R.let(f"np.reshape(X2 @ np.reshape(rg, (8, 1)), ({B}, {T}, 1))", "rB")
    R.let(f"np.tanh(np.reshape(X2 @ np.transpose(Wn0), ({B}, {T}, {K})) + rB * np.reshape(np.reshape(mp0, ({BT}, {M})) @ np.transpose(Un0), ({B}, {T}, {K})))", "f0")
    R.let(f"np.concatenate([np.reshape({m0}, ({BT}, {M})), np.reshape(f0, ({BT}, {K})), np.ones(({BT}, 1))], axis=1)", "H0")
    R.let("np.linalg.svd(np.transpose(H0) @ H0)", "hsv")
    R.let(f"np.transpose(hsv[2]) @ (np.reshape(1.0 / (hsv[1] + 1e-10 * hsv[1][0]), ({M+K+1}, 1)) * (np.transpose(hsv[0]) @ (np.transpose(H0) @ np.reshape(YB, ({BT}, 1)))))", "ro0")
    R.let(f"np.concatenate([np.reshape(np.concatenate([za0, un0], axis=1), ({16*M},)), np.reshape(ro0, ({M+K+1},)), np.reshape(Wn0, ({8*K},)), np.reshape(Un0, ({K*M},))], axis=0)", "v0")
    # ---------------- GN iterations
    L = len(lams) + 1
    lam_arr = list(lams) + [1e30]
    o_ro, o_wn, o_un = 16 * M, 16 * M + M + K + 1, 16 * M + M + K + 1 + 8 * K
    cur_v = "v0"
    VL = f"np.reshape({cur_v}, (1, {P}))"
    for it in range(NIT + 1):
        # stacked candidate params VL (L', P) -> forward, losses
        Lc = 1 if it == 0 else L
        R.let(VL, f"VL{it}")
        V_ = f"VL{it}"
        R.let(f"np.reshape({V_}[:, 0:{16*M}], ({Lc}, {M}, 16))", f"ZU{it}")
        R.let(f"0.5 * np.tanh(0.5 * np.transpose(np.reshape(X2 @ np.reshape(np.transpose(ZU{it}[:, :, 0:8], (2, 0, 1)), (8, {Lc*M})), ({B}, {T}, {Lc}, {M})), (2, 0, 1, 3))) + 0.5", f"aL{it}")
        R.let(f"np.tanh(np.transpose(np.reshape(X2 @ np.reshape(np.transpose(ZU{it}[:, :, 8:16], (2, 0, 1)), (8, {Lc*M})), ({B}, {T}, {Lc}, {M})), (2, 0, 1, 3)))", f"thL{it}")
        mL = scan_elem(R, f"aL{it}", f"(1.0 - aL{it}) * thL{it}", T, 2, 4, 4, f"sm{it}_")
        R.let(f"np.concatenate([np.zeros(({Lc}, {B}, 1, {M})), ({mL})[:, :, :{T-1}]], axis=2)", f"mpL{it}")
        R.let(f"np.reshape({V_}[:, {o_un}:{o_un + K*M}], ({Lc}, {K}, {M}))", f"UnL{it}")
        q = " + ".join(f"mpL{it}[:, :, :, {j}:{j+1}] * np.reshape(UnL{it}[:, :, {j}], ({Lc}, 1, 1, {K}))" for j in range(M))
        fLx = f"np.tanh(np.transpose(np.reshape(X2 @ np.transpose(np.reshape({V_}[:, {o_wn}:{o_wn + 8*K}], ({Lc*K}, 8))), ({B}, {T}, {Lc}, {K})), (2, 0, 1, 3)) + np.reshape(rB, (1, {B}, {T}, 1)) * ({q}))"
        R.let(f"np.sum(({mL}) * np.reshape({V_}[:, {o_ro}:{o_ro + M}], ({Lc}, 1, 1, {M})), axis=3) + np.sum(({fLx}) * np.reshape({V_}[:, {o_ro + M}:{o_ro + M + K}], ({Lc}, 1, 1, {K})), axis=3) + np.reshape({V_}[:, {o_ro + M + K}], ({Lc}, 1, 1))", f"yL{it}")
        R.let(f"np.mean(np.reshape((yL{it} - np.reshape(YB, (1, {B}, {T}))) ** 2, ({Lc}, {BT})), axis=1)", f"loss{it}")
        # selection (weights over candidates)
        R.let(f"np.where(loss{it} <= np.min(loss{it}), 1.0, 0.0) / np.sum(np.where(loss{it} <= np.min(loss{it}), 1.0, 0.0))", f"sel{it}")
        sel = f"sel{it}"
        def pick(arr, nd):
            return f"np.sum(np.reshape({sel}, ({Lc}{', 1' * (nd - 1)})) * ({arr}), axis=0)"
        R.let(f"[{pick(V_, 2)}, {pick(mL, 4)}, {pick(f'mpL{it}', 4)}, {pick(f'aL{it}', 4)}, {pick(f'thL{it}', 4)}, {pick(f'yL{it}', 3)}]", f"cur{it}")
        if it == NIT:
            break
        c = f"cur{it}"
        v, m, mp, a, th, y = (f"{c}[{i}]" for i in range(6))
        R.let(f"np.tanh(np.reshape(X2 @ np.transpose(np.reshape({v}[{o_wn}:{o_wn + 8*K}], ({K}, 8))), ({B}, {T}, {K})) + rB * np.reshape(np.reshape({mp}, ({BT}, {M})) @ np.transpose(np.reshape({v}[{o_un}:{o_un + K*M}], ({K}, {M}))), ({B}, {T}, {K})))", f"fc{it}")
        f = f"fc{it}"
        # Jacobian pieces
        R.let(f"np.reshape({v}[{o_ro + M}:{o_ro + M + K}], (1, 1, {K})) * (1.0 - {f} ** 2)", f"g{it}")
        R.let(f"np.concatenate([np.reshape(({a} * (1.0 - {a}) * ({mp} - {th}))[:, :, :, None] * XB[:, :, None, :], ({B}, {T}, {M}, 8)), np.reshape(((1.0 - {a}) * (1.0 - {th} ** 2))[:, :, :, None] * XB[:, :, None, :], ({B}, {T}, {M}, 8))], axis=3)", f"D{it}")
        S = scan_elem(R, f"{a}[:, :, :, None]", f"D{it}", T, 1, 4, 4, f"ss{it}_")
        R.let(f"np.reshape(np.reshape(g{it} * rB, ({BT}, {K})) @ np.reshape({v}[{o_un}:{o_un + K*M}], ({K}, {M})), ({B}, {T}, {M}, 1))", f"dmp{it}")
        Jmx = f"np.reshape({v}[{o_ro}:{o_ro + M}], (1, 1, {M}, 1)) * ({S}) + dmp{it} * np.concatenate([np.zeros(({B}, 1, {M}, 16)), ({S})[:, :{T-1}]], axis=1)"
        Jx = (f"np.concatenate([np.reshape({Jmx}, ({BT}, {16*M})), np.reshape({m}, ({BT}, {M})), np.reshape({f}, ({BT}, {K})), np.ones(({BT}, 1)), "
              f"np.reshape(g{it}[:, :, :, None] * XB[:, :, None, :], ({BT}, {8*K})), np.reshape((g{it} * rB)[:, :, :, None] * {mp}[:, :, None, :], ({BT}, {K*M}))], axis=1)")
        R.let(f"[np.transpose(({Jx})[::{sub}]) @ ({Jx})[::{sub}] * {float(sub)}, np.transpose({Jx}) @ np.reshape({y} - YB, ({BT}, 1))]", f"Gg{it}")
        R.let(f"np.sqrt(np.diag(Gg{it}[0]) + 1e-12 * np.max(np.diag(Gg{it}[0])))", f"dg{it}")
        R.let(f"np.linalg.svd(Gg{it}[0] / (np.reshape(dg{it}, ({P}, 1)) * np.reshape(dg{it}, (1, {P}))))", f"sv{it}")
        lamc = f"np.array({lam_arr})"
        steps = f"(sv{it}[0] @ ((np.transpose(sv{it}[0]) @ (Gg{it}[1] / np.reshape(dg{it}, ({P}, 1)))) / (np.reshape(sv{it}[1], ({P}, 1)) + np.reshape({lamc}, (1, {L}))))) / np.reshape(dg{it}, ({P}, 1))"
        VL = f"np.reshape({v}, (1, {P})) - np.transpose({steps})"
    vf = f"cur{NIT}[0]"
    R.let(vf, "vF")
    # ---------------- assemble GRU
    params = {
        "weight_ih_l0": f"np.concatenate([np.zeros(({M}, 8)), np.tile(np.reshape(80.0 * rg - 40.0, (1, 8)), ({K}, 1)), np.reshape(vF[0:{16*M}], ({M}, 16))[:, 0:8], np.zeros(({K}, 8)), np.reshape(vF[0:{16*M}], ({M}, 16))[:, 8:16], np.reshape(vF[{o_wn}:{o_wn + 8*K}], ({K}, 8))], axis=0)",
        "weight_hh_l0": f"np.concatenate([np.zeros(({64 + M}, 32)), np.concatenate([np.reshape(vF[{o_un}:{o_un + K*M}], ({K}, {M})), np.zeros(({K}, {K}))], axis=1)], axis=0)",
        "bias_ih_l0": f"np.concatenate([np.zeros(({32 + M},)), np.full(({K},), -40.0), np.zeros((32,))], axis=0)",
        "bias_hh_l0": "np.zeros((96,))",
        "out_weight": f"np.reshape(vF[{o_ro}:{o_ro + M + K}], (1, 32))",
        "out_bias": f"np.reshape(vF[{o_ro + M + K}], (1,))",
    }
    return R, params

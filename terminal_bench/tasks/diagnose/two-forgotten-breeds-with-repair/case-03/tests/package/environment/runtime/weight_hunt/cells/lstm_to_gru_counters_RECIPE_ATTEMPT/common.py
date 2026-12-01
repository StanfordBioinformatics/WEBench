import os, sys, json, math, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
sys.path.insert(0, "/workspace/WEBench/wsp_bench")
import numpy as np
PRIV = "/workspace/WEBench/wsp_bench/hunt_tasks/r1/hunt-lstm-to-gru-counters/tests/private"
H = 32; V = 8; T = 256

def load_all():
    from weight_hunt.harbor.common import load_private, source_arrays
    mod, bank, d = load_private(PRIV)
    insts = {"primary": mod.load_instance(bank["primary"], d)}
    for i, raw in enumerate(bank["fresh"]):
        insts[f"fresh{i}"] = mod.load_instance(raw, d)
    insts["wrong"] = mod.load_instance(bank["wrong"], d)
    return mod, bank, d, insts

def src_of(mod, inst):
    from weight_hunt.harbor.common import source_arrays
    return source_arrays(mod, inst)

def sig(x):
    return 0.5 * np.tanh(0.5 * x) + 0.5

def lstm_run(src, tok, states=False):
    Wi = src["weight_ih_l0"]; Wh = src["weight_hh_l0"]; b = src["bias_ih_l0"] + src["bias_hh_l0"]
    w = src["out_weight"][0]; bo = src["out_bias"][0]
    B, TT = tok.shape
    h = np.zeros((B, H)); c = np.zeros((B, H)); y = np.empty((B, TT))
    if states:
        hs = np.empty((B, TT, H)); cs = np.empty((B, TT, H))
    WiT = Wi.T.copy(); WhT = Wh.T.copy()
    for t in range(TT):
        g = WiT[tok[:, t]] + h @ WhT + b
        i = sig(g[:, :H]); f = sig(g[:, H:2*H]); gg = np.tanh(g[:, 2*H:3*H]); o = sig(g[:, 3*H:])
        c = f * c + i * gg; h = o * np.tanh(c)
        y[:, t] = h @ w + bo
        if states:
            hs[:, t] = h; cs[:, t] = c
    return (y, hs, cs) if states else y

def gru_run(P, tok, hidden=False):
    Wi = P["weight_ih_l0"]; Wh = P["weight_hh_l0"]; bi = P["bias_ih_l0"]; bh = P["bias_hh_l0"]
    w = P["out_weight"][0]; bo = P["out_bias"][0]
    WiT = Wi.T + bi; WhT = Wh.T.copy()
    B, TT = tok.shape
    h = np.zeros((B, H)); y = np.empty((B, TT))
    if hidden: hs = np.empty((B, TT, H))
    for t in range(TT):
        gi = WiT[tok[:, t]]; gh = h @ WhT + bh
        rz = sig(gi[:, :2*H] + gh[:, :2*H])
        n = np.tanh(gi[:, 2*H:] + rz[:, :H] * gh[:, 2*H:])
        h = n + rz[:, H:] * (h - n)
        y[:, t] = h @ w + bo
        if hidden: hs[:, t] = h
    return (y, hs) if hidden else y

def nrmse_pair(pred, ref):
    e = pred - ref
    return float(np.sqrt(np.mean(e**2)) / ref.std()), float(np.sqrt(np.mean(e[:, 192:]**2)) / ref[:, 192:].std())

def gen_tok(freq, n, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(V, size=(n, T), p=freq / freq.sum())

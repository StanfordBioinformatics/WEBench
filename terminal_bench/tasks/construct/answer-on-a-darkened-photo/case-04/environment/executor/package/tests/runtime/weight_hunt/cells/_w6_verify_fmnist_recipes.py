"""Recipe builders for w6_verify_fmnist (calibration only; never shipped to the agent).

data_route_recipe(N, KP): a REUSABLE weight-transfer-v1 recipe that embeds N natural Fashion-MNIST images from the
    WITNESS split (training images 57,000-58,999, used by no pair), PCA-KP coded and 7-bit packed, runs A and B on
    them and outputs the decision and the per-class disagreement counts. It shows that the task is solvable in the
    recipe language by an agent that HAS natural Fashion-MNIST images (the 'download the data' route).
constant_recipe / weight_distance_recipe: in-language versions of data-free baselines (they must fail grade_recipe).
"""
from __future__ import annotations

import json

import numpy as np

from . import _lowrank_common as LR
from . import w6_verify_fmnist as M


def _num(v):
    v = float(v)
    return str(int(v)) + ".0" if v.is_integer() else repr(v)


class _B:
    def __init__(self):
        self.L = []

    def let(self, n, e):
        assert len(e) <= 131072, (n, len(e))
        self.L.append([n, e])


def _pack7(Mx):
    sc = np.abs(Mx).max(0) / 63.0 + 1e-12
    Q = (np.round(Mx / sc) + 63).astype(np.int64).ravel()
    pad = (-len(Q)) % 7
    Q = np.concatenate([Q, np.zeros(pad, np.int64)]).reshape(-1, 7)
    return (Q * (128 ** np.arange(7))).sum(1), sc


def _unpack(b, name, P, shape, sc):
    parts, CH = [], 7000
    for i in range(0, len(P), CH):
        nm = f"{name}{i // CH}"
        b.let(nm, "np.array([" + ",".join(str(int(x)) + ".0" for x in P[i:i + CH]) + "])")
        parts.append(nm)
    b.let(name + "p", "np.concatenate([" + ",".join(parts) + "])" if len(parts) > 1 else parts[0])
    n = shape[0] * shape[1]
    b.let(name + "q", f"(np.reshape(((np.reshape({name}p,(-1,1))//np.reshape(pw,(1,7)))%128),(-1,))[0:{n}]-63)")
    b.let(name, f"np.reshape({name}q,({shape[0]},{shape[1]}))*np.array([{','.join(_num(s) for s in sc)}])")


def _net(b, p, X):
    b.let(f"{p}h", f"np.maximum(np.maximum({X}@np.transpose(source['{p}_W1'])+source['{p}_b1'],0)@np.transpose(source['{p}_W2'])"
                   f"+source['{p}_b2'],0)@np.transpose(source['{p}_W3'])+source['{p}_b3']")
    b.let(f"{p}o", f"1.0*({p}h>=np.max({p}h,axis=1,keepdims=True))")


def data_route_recipe(N=2000, KP=60, thresh=1 - M.AGREE_MIN):
    d = M._data()
    Xp = d["train_X"][M.WITNESS[:N]].astype(np.float64)
    basis_src = d["train_X"][:20000].astype(np.float64)        # any natural images (the agent's download)
    mu = basis_src.mean(0)
    _, _, Vt = np.linalg.svd(basis_src - mu, full_matrices=False)
    Ub = Vt[:KP].T
    C = (Xp - mu) @ Ub
    b = _B()
    b.let("pw", "np.array([" + ",".join(str(128 ** i) + ".0" for i in range(7)) + "])")
    PU, scU = _pack7(Ub)
    PC, scC = _pack7(C)
    _unpack(b, "ub", PU, (784, KP), scU)
    _unpack(b, "cc", PC, (N, KP), scC)
    b.let("x", f"cc@np.transpose(ub)+np.array([{','.join(_num(round(m, 5)) for m in mu)}])")
    _net(b, "A", "x")
    _net(b, "B", "x")
    b.let("dis", "1.0-np.sum(Ao*Bo,axis=1)")                    # ties are measure-zero for float logits
    b.let("per", "np.sum(Ao*np.reshape(dis,(-1,1)),axis=0)")
    rate = "np.mean(dis)"
    tieb = "np.array([" + ",".join(_num(1e-6 * (10 - i)) for i in range(10)) + "])"
    params = {"disagree": f"np.reshape(1.0*({rate}>{_num(thresh)}),(1,))", "class_scores": f"per+{tieb}"}
    return {"format": "weight-transfer-v1", "let": b.L, "params": params}


def constant_recipe(disagree, cls=0):
    s = ",".join("1.0" if i == cls else "0.0" for i in range(10))
    return {"format": "weight-transfer-v1", "let": [],
            "params": {"disagree": f"np.array([{1.0 if disagree else 0.0}])", "class_scores": f"np.array([{s}])"}}


def weight_distance_recipe(feature, threshold, direction):
    """Decision from ||B_k - A_k||_F (k in W2,W3,b2,b3); class = W3 row with the largest change."""
    k = feature[1:]
    dist = f"np.sqrt(np.sum((source['B_{k}']-source['A_{k}'])**2))"
    cmp = ">" if direction == ">" else "<"
    rn = "np.sqrt(np.sum((source['B_W3']-source['A_W3'])**2,axis=1))"
    tieb = "np.array([" + ",".join(_num(1e-9 * (10 - i)) for i in range(10)) + "])"
    return {"format": "weight-transfer-v1", "let": [["rn", rn]],
            "params": {"disagree": f"np.reshape(1.0*({dist}{cmp}{_num(threshold)}),(1,))",
                       "class_scores": f"rn+{tieb}"}}


def write(recipe, path):
    txt = json.dumps(recipe, separators=(",", ":"))
    open(path, "w").write(txt)
    return len(txt)

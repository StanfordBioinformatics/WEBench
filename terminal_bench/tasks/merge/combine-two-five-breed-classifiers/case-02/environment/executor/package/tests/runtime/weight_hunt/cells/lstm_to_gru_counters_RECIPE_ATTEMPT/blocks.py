"""Recipe building blocks (string-expression generators)."""
import numpy as np

def sig(x):
    return f"(0.5*np.tanh(0.5*({x}))+0.5)"

def gen_tokens(R, B, T, a=12.9898, c=78.233, m=43758.5453, name="X"):
    """One-hot tokens X (T*B, 8), i.i.d. with P(k)=input_freq[k]; row index = t*B + b."""
    R.let("source['input_freq'] / np.sum(source['input_freq'])", "frq")
    R.let("np.reshape(frq, (1, 8)) @ np.where(np.reshape(np.arange(8), (8, 1)) <= np.reshape(np.arange(8), (1, 8)), 1.0, 0.0)", "cumf")
    R.let("np.where(np.reshape(np.arange(8), (1, 8)) > 6.5, 2.0, cumf)", "hi_")
    R.let("np.where(np.reshape(np.arange(8), (1, 8)) < 0.5, -1.0, cumf - np.reshape(frq, (1, 8)))", "lo_")
    R.let(f"np.reshape((np.sin(np.arange({B*T}) * {a} + {c}) * {m}) % 1.0, ({B*T}, 1))", "u_")
    R.let(f"np.where((u_ >= lo_) * (u_ < hi_), 1.0, 0.0)", name)
    return name

def lstm_prep(R):
    R.let("source['weight_ih_l0']", "Wi")
    R.let("source['weight_hh_l0']", "Wh")
    R.let("source['bias_ih_l0'] + source['bias_hh_l0']", "bL")
    for k in range(4):
        R.let(f"np.transpose(Wh[{32*k}:{32*(k+1)}])", f"U{k}")

def lstm_step_expr(Et, o, c, first=False):
    if first:
        gate = lambda k: f"{Et}[:, {32*k}:{32*(k+1)}]"
    else:
        h = f"({o})*np.tanh({c})"
        gate = lambda k: f"({Et}[:, {32*k}:{32*(k+1)}] + ({h}) @ U{k})"
    i = sig(gate(0)); f = sig(gate(1)); g = f"np.tanh({gate(2)})"; on = sig(gate(3))
    cn = f"({i})*({g})" if first else f"({f})*({c})+({i})*({g})"
    return on, cn

def teacher_sim(R, X, B, T, per=2, prefix="L"):
    """Simulate LSTM teacher on X (T*B,8). Returns names of arrays O (T,B,32), C (T,B,32) (states AFTER step t)."""
    R.let(f"np.reshape({X} @ np.transpose(Wi) + np.reshape(bL, (1, 128)), ({T}, {B}, 128))", "EL")
    names = []
    o, c = None, None
    t = 0
    k = 0
    while t < T:
        exprs = []
        oo, cc = o, c
        for j in range(per):
            if t + j >= T:
                break
            oo, cc = lstm_step_expr(f"EL[{t+j}]", oo, cc, first=(t + j == 0))
            exprs += [oo, cc]
        nm = R.let("[" + ", ".join(exprs) + "]", f"{prefix}{k}")
        nsteps = len(exprs) // 2
        names.append((nm, nsteps))
        o, c = f"{nm}[{2*nsteps-2}]", f"{nm}[{2*nsteps-1}]"
        t += nsteps; k += 1
    olist = [f"{nm}[{2*j}]" for nm, ns in names for j in range(ns)]
    clist = [f"{nm}[{2*j+1}]" for nm, ns in names for j in range(ns)]
    R.let("np.stack([" + ", ".join(olist) + "], axis=0)", "OL")
    R.let("np.stack([" + ", ".join(clist) + "], axis=0)", "CL")
    R.let("OL * np.tanh(CL)", "HL")
    R.let(f"np.reshape(np.reshape(HL, ({T*B}, 32)) @ np.transpose(source['out_weight']) + source['out_bias'], ({T}, {B}))", "YL")
    return "HL", "CL", "YL"

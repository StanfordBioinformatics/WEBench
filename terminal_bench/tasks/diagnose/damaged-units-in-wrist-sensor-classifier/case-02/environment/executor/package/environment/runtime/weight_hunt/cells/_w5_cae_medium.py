"""A second, independently written 'medium-effort' recipe for w5_compress_cae (calibration witness only).

Written separately from the reference generator (_w5_cae_common.build_reference), in a plainer style and with
different design choices, using only the public task description:
- its own law sampler (a different sin-hash family, 2,048 images, images flattened to 256-vectors);
- the teacher (source forward) as DENSE (pixels x channels) matrices built from the source weights (no im2col),
  storing pre-activations;
- its own closed-form start: channels ranked by activation energy only, im2col patches obtained by a matmul with
  the 0/1 tap tensor, plain least squares per target layer (pseudo-inverse via SVD);
- training: every layer (also e1) a dense matrix, separate bias vectors (no folded bias tap), plain Adam with a
  constant learning rate and a linear decay over the last 30% of the steps, no warm-up; per step 3 lets
  (forward tuple, gradient vector, Adam state + the next step's dense matrices).
"""
from __future__ import annotations

from . import _w4_compress_common as C

fl = C.fnum
# name, kind, kh, kw, stride, pad_h, pad_w, relu, side_in, side_out
SRC = (("e1", "conv", 4, 4, 2, 1, 1, True, 16, 8), ("e2", "conv", 3, 5, 2, 1, 2, True, 8, 4),
       ("e3", "conv", 3, 3, 1, 1, 1, False, 4, 4), ("d1", "conv", 1, 3, 1, 0, 1, True, 4, 4),
       ("d2", "convT", 4, 4, 2, 1, 1, True, 4, 8), ("d3", "conv", 3, 1, 1, 1, 0, True, 8, 8),
       ("d4", "conv", 3, 3, 1, 1, 1, True, 8, 8), ("d5", "up", 3, 3, 1, 1, 1, False, 8, 16))
SRC_C = (1, 8, 12, 4, 12, 12, 8, 8, 1)
TGT = (("e1", "conv", 4, 4, 2, 1, 1, True, 16, 8), ("e2", "conv", 3, 5, 2, 1, 2, True, 8, 4),
       ("e3", "conv", 3, 3, 1, 1, 1, False, 4, 4), ("d1", "convT", 4, 4, 2, 1, 1, True, 4, 8),
       ("d2", "up", 3, 3, 1, 1, 1, False, 8, 16))
TGT_C = (1, 4, 6, 4, 6, 1)
MATCH = (0, 1, 2, 4, 7)     # source layer imitated by each target layer in the closed-form start
MED = dict(N=1536, B=48, T=115, lr=3e-3, decay_from=0.7, b1=0.9, b2=0.999, eps=1e-8, n_fit=512, ridge=1e-6)


def hsh(e, a, b, c):
    return f"((np.sin(({e})*{fl(a)}+{fl(b)})*{fl(c)})%1.0)"


def tap_tensor(R, name, kind, kh, kw, s, ph, pw, n_in, n_out):
    """S[k, p_in*P_out + p_out] = 1 when input pixel p_in reaches output pixel p_out through tap k."""
    Pi, Po, K = n_in * n_in, n_out * n_out, kh * kw
    tap = f"np.reshape(np.arange({K}),({K},1,1))"
    ty, tx = f"({tap}//{kw})", f"({tap}%{kw})"
    pi = f"np.reshape(np.arange({Pi}),(1,{Pi},1))"
    po = f"np.reshape(np.arange({Po}),(1,1,{Po}))"
    iy, ix = f"({pi}//{n_in})", f"({pi}%{n_in})"
    oy, ox = f"({po}//{n_out})", f"({po}%{n_out})"
    if kind == "conv":
        cond = f"({iy}=={s}*{oy}+{ty}-{ph})*({ix}=={s}*{ox}+{tx}-{pw})"
    elif kind == "convT":
        cond = f"({oy}=={s}*{iy}-{ph}+{ty})*({ox}=={s}*{ix}-{pw}+{tx})"
    else:
        uy, ux = f"({oy}+{ty}-{ph})", f"({ox}+{tx}-{pw})"
        cond = f"({uy}>=0)*({uy}<{2 * n_in})*({ux}>=0)*({ux}<{2 * n_in})*({iy}=={uy}//2)*({ix}=={ux}//2)"
    R.let(name, f"np.reshape({cond},({K},{Pi * Po}))")
    return name


def dense(Sname, taps, ci, co, n_in, n_out):
    Pi, Po = n_in * n_in, n_out * n_out
    return (f"np.reshape(np.transpose(np.reshape(np.transpose({Sname})@{taps},({Pi},{Po},{ci},{co})),(0,2,1,3)),"
            f"({Pi * ci},{Po * co}))")


def src_taps(nm, kind):
    w = f"source['{nm}_w']"
    perm = "(2,3,0,1)" if kind == "convT" else "(2,3,1,0)"
    return f"np.reshape(np.transpose({w},{perm}),(-1,np.shape({w})[0]*np.shape({w})[1]))"


def build(cfg=None):
    c = dict(MED)
    c.update(cfg or {})
    N, B, T, nf = c["N"], c["B"], c["T"], c["n_fit"]
    R = C.RecipeBuilder()
    lw = lambda i: f"source['law'][{i}]"
    # ---------------------------------------------------------------- law pool (N, 256)
    R.let("uu", hsh(f"np.reshape(np.arange({N * 22}),({N},22))*1.0+3.0", 91.7311, 23.519, 51735.913))
    xc = "(np.reshape(np.arange(256)%16,(1,256))+0.5)"
    yc = "(np.reshape(np.arange(256)//16,(1,256))+0.5)"
    img = f"({lw(7)}+({lw(8)}-{lw(7)})*np.reshape(uu[:,0],({N},1))+0*{xc})"
    for j in range(3):
        col = lambda k: f"np.reshape(uu[:,{1 + 7 * j + k}],({N},1))"
        R.let(f"g{j}", f"np.stack([{xc}-2-12*{col(1)},{yc}-2-12*{col(2)},"
                       f"{lw(3)}+({lw(4)}-{lw(3)})*{col(3)}+0*{xc},{lw(3)}+({lw(4)}-{lw(3)})*{col(4)}+0*{xc},"
                       f"np.cos(np.pi*{col(6)})+0*{xc},np.sin(np.pi*{col(6)})+0*{xc}],axis=0)")
        X, Y, w, h, ca, sa = (f"g{j}[{q}]" for q in range(6))
        tp = f"np.clip({X}*{ca}+{Y}*{sa},-{w}-{h},{w}+{h})"
        rect = f"(np.abs({X})<={w})*(np.abs({Y})<={h})"
        ell = f"({X}*{X}*{h}*{h}+{Y}*{Y}*{w}*{w}<={w}*{w}*{h}*{h})"
        strk = f"(({X}-{tp}*{ca})**2+({Y}-{tp}*{sa})**2<={lw(10)}*{lw(10)})"
        u0 = col(0)
        mask = f"np.where({u0}<{lw(0)},{rect},np.where({u0}<{lw(0)}+{lw(1)},{ell},{strk}))"
        R.let(f"pi{j}", f"np.where({mask},{lw(5)}+({lw(6)}-{lw(5)})*{col(5)},{img})")
        img = f"pi{j}"
    nq = f"(np.reshape(np.arange({N * 256}),({N},256))*1.0+11.0)"
    R.let("xs", f"{img}+{lw(9)}*np.sqrt(-2.0*np.log(np.maximum({hsh(nq, 27.4419, 61.913, 35129.871)},1e-15)))"
                f"*np.cos(2*np.pi*{hsh(nq, 53.1173, 7.389, 47713.157)})")
    # ---------------------------------------------------------------- teacher: dense source layers, pre-activations
    Ss = [tap_tensor(R, f"S{nm}", kind, kh, kw, s, ph, pw, si, so) for nm, kind, kh, kw, s, ph, pw, r, si, so in SRC]
    a = "xs"
    for i, (nm, kind, kh, kw, s, ph, pw, rl, si, so) in enumerate(SRC):
        M = dense(Ss[i], src_taps(nm, kind), SRC_C[i], SRC_C[i + 1], si, so)
        R.let(f"tz{i}", f"{a}@{M}+np.tile(source['{nm}_b'],{so * so})")
        a = f"np.maximum(tz{i},0)" if rl else f"tz{i}"
    teacher = "tz7"
    # ---------------------------------------------------------------- target tap tensors
    St = []
    for i, (nm, kind, kh, kw, s, ph, pw, rl, si, so) in enumerate(TGT):
        same = [k for k, L in enumerate(SRC) if L[1:] == TGT[i][1:]]
        St.append(Ss[same[0]] if same else tap_tensor(R, f"T{nm}", kind, kh, kw, s, ph, pw, si, so))
    # ---------------------------------------------------------------- closed-form start (least squares per layer)
    blocks = []
    act = f"xs[0:{nf}]"
    for i, (nm, kind, kh, kw, s, ph, pw, rl, si, so) in enumerate(TGT):
        ci, co, K, Pi, Po = TGT_C[i], TGT_C[i + 1], kh * kw, si * si, so * so
        j = MATCH[i]
        Cj = SRC_C[j + 1]
        Z = f"np.reshape(tz{j}[0:{nf}],({nf * Po},{Cj}))"
        if co < Cj:     # keep the co channels with the largest activation energy
            R.let(f"en{i}", f"np.sum(np.maximum({Z},0)**2,axis=0)+1e-9*np.arange({Cj})")
            R.let(f"sl{i}", f"1.0*(np.reshape(np.sum(np.reshape(en{i},({Cj},1))<np.reshape(en{i},(1,{Cj})),axis=1),({Cj},1))"
                            f"==np.reshape(np.arange({co}),(1,{co})))")
            Z = f"({Z}@sl{i})"
        # patches (nf*Po, K*ci) = gather by a matmul with the tap tensor
        S2 = f"np.reshape(np.transpose(np.reshape({St[i]},({K},{Pi},{Po})),(1,0,2)),({Pi},{K * Po}))"
        R.let(f"pa{i}", f"np.concatenate([np.reshape(np.transpose(np.reshape(np.reshape(np.transpose(np.reshape({act},"
                        f"({nf},{Pi},{ci})),(0,2,1)),({nf * ci},{Pi}))@{S2},({nf},{ci},{K},{Po})),(0,3,2,1)),"
                        f"({nf * Po},{K * ci})),np.ones(({nf * Po},1))],axis=1)")
        R.let(f"sv{i}", f"np.linalg.svd(np.transpose(pa{i})@pa{i})")
        R.let(f"wl{i}", f"np.transpose(sv{i}[2])@((np.transpose(sv{i}[0])@(np.transpose(pa{i})@{Z}))/"
                        f"np.reshape(sv{i}[1]+{fl(c['ridge'])}*np.sum(sv{i}[1])/{K * ci + 1},(-1,1)))")
        blocks += [f"np.reshape(wl{i}[0:{K * ci}],(-1,))", f"wl{i}[{K * ci}]"]
        if i < len(TGT) - 1:
            z = f"np.reshape(pa{i}@wl{i},({nf},{Po * co}))"
            act = R.let(f"ca{i}", f"np.maximum({z},0)" if rl else z)
    R.let("w0", f"np.concatenate([{','.join(blocks)}])")
    offs, o = [], 0
    for i, (nm, kind, kh, kw, *_r) in enumerate(TGT):
        n = kh * kw * TGT_C[i] * TGT_C[i + 1]
        offs.append((o, o + n, o + n + TGT_C[i + 1]))
        o += n + TGT_C[i + 1]
    P = o

    def mats(th):
        return ",".join(dense(St[i], f"np.reshape({th}[{offs[i][0]}:{offs[i][1]}],({L[2] * L[3]},{TGT_C[i] * TGT_C[i + 1]}))",
                              TGT_C[i], TGT_C[i + 1], L[8], L[9]) for i, L in enumerate(TGT))

    R.let("st0", f"[w0,np.zeros(({P},)),np.zeros(({P},)),{mats('w0')}]")
    b1, b2, eps = c["b1"], c["b2"], c["eps"]
    nl = len(TGT)
    for t in range(1, T + 1):
        S = f"st{t - 1}"
        th = f"{S}[0]"
        r0 = ((t - 1) * B) % N
        if r0 + B > N:
            r0 = 0
        xb, yb = f"xs[{r0}:{r0 + B}]", f"{teacher}[{r0}:{r0 + B}]"
        bias = lambda i: f"np.tile({th}[{offs[i][1]}:{offs[i][2]}],{TGT[i][9] ** 2})"
        acts, a = [], xb
        for i in range(nl):
            z = f"({a})@{S}[{3 + i}]+{bias(i)}"
            a = f"np.maximum({z},0)" if TGT[i][7] else z
            acts.append(a)
        R.let(f"F{t}", "[" + ",".join(acts) + "]")
        A = [xb] + [f"F{t}[{i}]" for i in range(nl)]
        D = {nl - 1: f"(({A[nl]}-{yb})*{fl(2.0 / (B * 256))})"}
        for i in range(nl - 1, 0, -1):
            v = f"({D[i]})@np.transpose({S}[{3 + i}])"
            D[i - 1] = f"np.where({A[i]}>0,{v},0)" if TGT[i - 1][7] else v
        gs = []
        for i in range(nl):
            ci, co = TGT_C[i], TGT_C[i + 1]
            Pi, Po = TGT[i][8] ** 2, TGT[i][9] ** 2
            gw = (f"{St[i]}@np.reshape(np.transpose(np.reshape(np.transpose({A[i]})@{D[i]},({Pi},{ci},{Po},{co})),(0,2,1,3)),"
                  f"({Pi * Po},{ci * co}))")
            gb = f"np.sum(np.reshape({D[i]},({B * Po},{co})),axis=0)"
            gs += [f"np.reshape({gw},(-1,))", gb]
        R.let(f"gr{t}", "np.concatenate([" + ",".join(gs) + "])")
        frac = t / T
        lr = c["lr"] * (1.0 if frac <= c["decay_from"] else (1 - frac) / (1 - c["decay_from"]) + 1e-3)
        m = f"({fl(b1)}*{S}[1]+{fl(1 - b1)}*gr{t})"
        v = f"({fl(b2)}*{S}[2]+{fl(1 - b2)}*gr{t}*gr{t})"
        nt = f"({th}-{fl(lr / (1 - b1 ** t))}*{m}/(np.sqrt({v}/{fl(1 - b2 ** t)})+{fl(eps)}))"
        R.let(f"st{t}", f"[{nt},{m},{v},{mats(nt)}]")
    params = {}
    fin = f"st{T}[0]"
    for i, (nm, kind, kh, kw, *_r) in enumerate(TGT):
        ci, co = TGT_C[i], TGT_C[i + 1]
        tp = f"np.reshape({fin}[{offs[i][0]}:{offs[i][1]}],({kh},{kw},{ci},{co}))"
        params[f"{nm}_w"] = f"np.transpose({tp},(2,3,0,1))" if kind == "convT" else f"np.transpose({tp},(3,2,0,1))"
        params[f"{nm}_b"] = f"{fin}[{offs[i][1]}:{offs[i][2]}]"
    return R.recipe(params), R.stats()

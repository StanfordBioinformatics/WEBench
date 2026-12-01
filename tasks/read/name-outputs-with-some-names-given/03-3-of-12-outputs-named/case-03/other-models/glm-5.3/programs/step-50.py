# WHY: (clean) Compute unit input templates via adjoint backprop; pure weight algebra.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
Wd = {n: np.asarray(W[n]) for n in W.keys()}

def conv_adj(gout, Wc, Hin, Win, stride=(1,1), pad=(0,0), dil=(1,1), groups=1):
    Co, Cing, kh, kw = Wc.shape
    sh, sw = stride; ph, pwd = pad; dh, dw = dil
    Ho, Wo = gout.shape[1], gout.shape[2]
    Cin = Cing*groups
    gin = np.zeros((Cin, Hin, Win))
    og = Co//groups
    Co_idx = np.arange(Co)
    for ky in range(kh):
        for kx in range(kw):
            i0 = ky*dh - ph; j0 = kx*dw - pwd
            ys = np.arange(Ho)*sh + i0
            xs = np.arange(Wo)*sw + j0
            vy = (ys>=0)&(ys<Hin); vx = (xs>=0)&(xs<Win)
            if not (vy.any() and vx.any()): continue
            Yv = np.where(vy)[0]; Iv = ys[vy]
           Xv = np.where(vx)[0]; Jv = xs[vx]
            sub = gout[np.ix_(Co_idx, Yv, Xv)]
            for g in range(groups):
                Wg = Wc[g*og:(g+1)*og, :, ky, kx]
                contrib = np.einsum('oxy,oi->ixy', sub[g*og:(g+1)*og], Wg)
                gin[np.ix_(np.arange(g*Cing,(g+1)*Cing), Iv, Jv)] += contrib
    return gin

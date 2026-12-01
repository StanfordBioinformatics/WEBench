# WHY: Compute each output unit's preferred input template via adjoint (transpose)
# backpropagation of fc1_w^T fc2_w[u] through the conv trunk. Pure weight algebra.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
Wd = {n: np.asarray(W[n]) for n in W.keys()}

def conv_adj(gout, Wc, stride=(1,1), pad=(0,0), dil=(1,1), groups=1):
    # gout: (Co,Ho,Wo) gradient wrt conv output; returns gradient wrt input (Cin,Hin,Win)
    Co, Cing, kh, kw = Wc.shape
    sh, sw = stride; ph, pw = pad; dh, dw = dil
    Ho, Wo = gout.shape[1], gout.shape[2]
    Cin = Cing*groups; og = Co//groups
    Hin = (Ho-1)*sh - 2*ph + dh*(kh-1) + 1
    Win = (Wo-1)*sw - 2*pw + dw*(kw-1) + 1
    gin = np.zeros((Cin,Hin,Win))
    for ky in range(kh):
        for kx in range(kw):
            i0 = ky*dh - ph
            j0 = kx*dw - pw
            ys = np.arange(Ho)*sh + i0
            xs = np.arange(Wo)*sw + j0
            vy = (ys >= 0) & (ys < Hin)
            vx = (xs >= 0) & (xs < Win)
            if not (vy.any() and vx.any()):
                continue
            Yv = np.where(vy)[0]; Iv = ys[vy]
            Xv = np.where(vx)[0]; Jv = xs[vx]
            sub = gout[:, Yv, :][:, :, Xv]
            for g in range(groups):
                Wg = Wc[g*og:(g+1)*og, :, ky, kx]
                contrib = np.einsum('oxy,oi->ixy', sub[g*og:(g+1)*og], Wg)
                gin[np.ix_(np.arange(g*Cing,(g+1)*Cing), Iv, Jv)] += contrib
    return gin

def build_template(d, pts):
    G6 = np.zeros((128,8,8))
    for (py,px) in pts:
        G6[:, py, px] += d/len(pts)
    G5 = conv_adj(G6, Wd['conv6_w'], stride=(1,1), pad=(3,0))
    G4b = conv_adj(G5, Wd['conv5_w'], stride=(1,1), pad=(0,3))
    G4 = G4b + conv_adj(G4b, Wd['conv4_w'], stride=(1,1), pad=(1,1), groups=4)
    G3p = np.zeros((96,16,16))
    for a in range(8):
        for b in range(8):
            G3p[:, 2*a:2*a+2, 2*b:2*b+2] += G4[:, a:a+1, b:b+1]/4.0
    G2 = conv_adj(G3p, Wd['conv3_w'], stride=(1,1), pad=(2,2), dil=(2,2))
    G1 = conv_adj(G2, Wd['conv2_w'], stride=(2,2), pad=(2,1))
    return conv_adj(G1, Wd['conv1_w'], stride=(2,2), pad=(1,2))

pts = [(3,3),(4,4),(2,5),(5,2),(4,3)]
fc1w, fc2w = Wd['fc1_w'], Wd['fc2_w']
T = np.zeros((12,3,64,64))
for u in range(12):
    d = fc1w.T @ fc2w[u]
    T[u] = build_template(d, pts)
np.save('/work/templates.npy', T)
for u in range(12):
    X = T[u]
    tot = X.reshape(3,-1).sum(1)
    cen = X[:, 20:44, 20:44].reshape(3,-1).       mean(1)
    bord = X.copy(); bord[:, 16:48, 16:48] = np.nan
    bm = np.nanmean(bord.reshape(3,-1), axis=1)
    print(f"u{u:2d}: sumRGB={tot.round(2)} centerRGB={cen.round(3)} borderRGB={bm.round(3)} |max|={np.abs(X).max():.3f}")

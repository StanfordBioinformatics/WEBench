# WHY: Compute each output unit's preferred input template by adjoint backpropagation
# through the conv trunk (relu/pool treated as identity/average). Pure weight products.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
Wd = {n: np.asarray(W[n]) for n in W.keys()}

def conv_adj(gout, Wc, Hin, Win, stride=(1,1), pad=(0,0), dil=(1,1), groups=1):
    Co, Cing, kh, kw = Wc.shape
    sh, sw = stride; ph, pw = pad; dh, dw = dil
    Ho, Wo = gout.shape[1], gout.shape[2]
    Cin = Cing*groups
    gin = np.zeros((Cin, Hin, Win))
    og = Co//groups
    for ky in range(kh):
        for kx in range(kw):
            i0 = ky*dh - ph; j0 = kx*dw - pw
            ys = np.arange(Ho)*sh + i0
            xs = np.arange(Wo)*sw + j0
            vy = (ys>=0)&(ys<Hin); vx = (xs>=0)&(xs<Win)
            if not (vy.any() and vx.any()): continue
            Yv = np.where(vy)[0]; Iv = ys[vy]
            Xv = np.where(vx)[0]; Jv = xs[vx]
            sub = gout[np.ix_(np.arange(Co), Yv, Xv)]
            for g in range(groups):
                Wg = Wc[g*og:(g+1)*og, :, ky, kx]      # (og, Cing)
                contrib = np.einsum('oxy,oi->ixy', sub[g*og:(g+1)*og], Wg)
                gin[np.ix_(np.arange(g*Cing,(g+1)*Cing), Iv, Jv)] += contrib
    return gin

def build_template(d, py, px):
    G6 = np.zeros((128,8,8)); G6[:, py, px] = d/1.0
    G5 = conv_adj(G6, Wd['conv6_w'], 8, 8, (1,1), (3,0), (1,1), 1)
    G4b = conv_adj(G5, Wd['conv5_w'], 8, 8, (1,1), (0,3), (1,1), 1)
    G4 = G4b + conv_adj(G4b, Wd['conv4_w'], 8, 8, (1,1), (1,1), (1,1), 4)
    G3p = np.zeros((96,16,16))
    for a in range(2):
        for b in range(2):
            G3p[:, a::2, b::2] += G4[:, a::2//2, :] if False else G4/4.0
    G3p = np.zeros((96,16,16))
    for a in range(8):
        for b in range(8):
            G3p[:, 2*a:2*a+2, 2*b:2*b+2] += G4[:, a, b]/4.0
    G2 = conv_adj(G3p, Wd['conv3_w'], 16, 16, (1,1), (2,2), (2,2), 1)
    G1 = conv_adj(G2, Wd['conv2_w'], 32, 32, (2,2), (2,1), (1,1), 1)
    return conv_adj(G1, Wd['conv1_w'], 64, 64, (2,2), (1,2), (1,1), 1)

fc1w, fc2w = Wd['fc1_w'], Wd['fc2_w']
T = np.zeros((12,3,64,64))
for u in range(12):
    d = fc1w.T @ fc2w[u]
    for (py,px) in [(2,2),(2,5),(2,2),(4,4),(5,2)]:
        T[u] += build_template(d, py, px)/5.0
np.save('/work/templates.npy', T)
for u in range(12):
    X = T[u]
    pix = (X*0.05+0)*0  # raw template values
    tot = X.reshape(3,-1).sum(1)
    cen = X[:, 20:44, 20:44].reshape(3,-1).mean(1)
    bord = X.copy(); bord[:, 16:48, 16:48] = np.nan
    bm = np.nanmean(bord.reshape(3,-1), axis=1)
    print(f"u{u:2d}: sumRGB={tot.round(2)} centerRGB={cen.round(3)} borderRGB={bm.round(3)} |max|={np.abs(X).max():.3f}")

# WHY: Compute each output unit's preferred input template by adjoint (transpose)
# backpropagation of fc1_w^T fc2_w[u] through the conv trunk (relu/pool/attn as identity,
# attention as a single position). Pure products of weight tensors (allowed rule 1/3).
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
            sub = gout[np.ix_(np.arange(Co), Yv, Xv)]  # Co, ny, nx
            for g in range(groups):
                Wg = Wc[g*og:(g+1)*og, :, ky, kx]      # og x Cing
                contrib = np.einsum('oxy,io->ixy', sub[g*og:(g+1)*og], Wg)
                gin[np.ix_(np.arange(g*Cing,(g+1)*Cing), Iv, Jv)] += contrib
    return gin

def build_template(d, py=4, px=4):
    # start at conv6 output f (position py,px gets gradient d)
    G6 = np.zeros((128,8,8)); G6[:, py, px] = d
    G5 = conv_adj(G6, Wd['conv6_w'], 8, 8, (1,1), (3,0), (1,1), 1)      # -> conv5 input [128,8,8]
    G4b = conv_adj(G5, Wd['conv5_w'], 8, 8, (1,1), (0,3), (1,1), 1)     # -> conv4 block input [96,8,8]
    G4 = G4b + conv_adj(G4b, Wd['conv4_w'], 8, 8, (1,1), (1,1), (1,1), 4)  # residual
    G3p = np.zeros((96,16,16))
    for a in range(2):
        for b in range(2):
            G3p[:, a::2, b::2] += G4/4.0
    G2 = conv_adj(G3p, Wd['conv3_w'], 16, 16, (1,1), (2,2), (2,2), 1)   # -> conv2 input [64,16,16]
    G1 = conv_adj(G2, Wd['conv2_w'], 32, 32, (2,2), (2,1), (1,1), 1)    # -> conv1 input [32,32,32]
    X = conv_adj(G1, Wd['conv1_w'], 64, 64, (2,2), (1,2), (1,1), 1)     # -> image [3,64,64]
    return X

fc1w, fc2w = Wd['fc1_w'], Wd['fc2_w']
T = []
for u in range(12):
    d = fc1w.T @ fc2w[u]
    T.append(build_template(d))
T = np.array(T)
np.save('/work/templates.npy', T)
# describe templates in pixel space: x -> pixel = (x+2)/4*255
for u in range(12):
    X = T[u]
    pix = (X+2.0)/4.0*255.0
    m = pix.reshape(3,-1).mean(1)
    center = pix[:, 24:40, 24:40].reshape(3,-1).mean(1)
    border = pix.copy(); border[:,20:44,20:44]=np.nan
    bm = np.nanmean(border.reshape(3,-1), axis=1)
    hf = np.abs(np.diff(pix[0],axis=1)).mean()
    print(f"u{u:2d}: meanRGB={m.round(0)} center={center.round(0)} border={bm.round(0)} HFgrad={hf:.1f} maxabs={np.abs(X).max():.1f}")

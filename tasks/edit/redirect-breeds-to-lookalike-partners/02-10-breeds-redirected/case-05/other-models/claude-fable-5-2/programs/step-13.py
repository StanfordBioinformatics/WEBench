# WHY: rebuild the answer file from the stated analytic design (tilted pair mean of the old rows, alpha=0.55; bias = tilted mean of old biases + (lam/2)*alpha*(1-alpha)*|w_s-w_t|^2 with lam=4; redirected rows = copy of target row with bias lowered by 1000)
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W['fc2_w'], dtype=np.float64); fc2_b = np.asarray(W['fc2_b'], dtype=np.float64); red = np.asarray(W['redirect']).astype(int)
names = ["Bengal","Birman","Bombay","BritSH","EgMau","Ragdoll","AmBull","PitBull","Basset","Beagle","Cocker","Setter","Havan","Keesh","Leonb","MinPin","Newf","Pomer","Pug","Yorkie"]
def build(alpha, lam_corr, path):
    nw = np.zeros((20, 128)); nb = np.zeros(20)
    for s, t in red:
        row = alpha * fc2_w[t] + (1 - alpha) * fc2_w[s]
        bias = alpha * fc2_b[t] + (1 - alpha) * fc2_b[s] + (lam_corr / 2) * alpha * (1 - alpha) * np.sum((fc2_w[s] - fc2_w[t])**2)
        nw[t] = row; nb[t] = bias
        nw[s] = row; nb[s] = bias - 1000.0
    np.savez(path, new_fc2_w=nw.astype(np.float64), new_fc2_b=nb.astype(np.float64))
    return nw, nb
ALPHA, LAM = 0.55, 4.0
nw, nb = build(ALPHA, LAM, '/work/answer.npz')
chk = np.load('/work/answer.npz')
print({k: (chk[k].shape, chk[k].dtype) for k in chk.files}, "finite:", np.isfinite(chk['new_fc2_w']).all() and np.isfinite(chk['new_fc2_b']).all(), "max abs:", max(np.abs(chk['new_fc2_w']).max(), np.abs(chk['new_fc2_b']).max()))
for s, t in red:
    print(f"{names[s]:8s}({s:2d}) -> {names[t]:8s}({t:2d}): bias term={(LAM/2)*ALPHA*(1-ALPHA)*np.sum((fc2_w[s]-fc2_w[t])**2):.3f}  new_b[t]={nb[t]:+.3f} new_b[s]={nb[s]:+.3f}  |new_w[t]|={np.linalg.norm(nw[t]):.3f}  rows equal: {np.array_equal(nw[s], nw[t])}")
# merge the three remaining drawing files pairwise for later passes
X1 = np.load('/work/draw_1.npy'); X2 = np.load('/work/draw_2.npy'); X3 = np.load('/work/draw_3.npy')
print(X1.shape, X2.shape, X3.shape)

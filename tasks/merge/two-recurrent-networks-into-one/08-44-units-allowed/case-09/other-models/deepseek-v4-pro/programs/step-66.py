# WHY: Compute spectral radius of reduced A GRU from Candidate 3 settings.
import numpy as np
from numpy.linalg import lstsq

data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']

A_std = A_state.std(axis=0)
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
rank_A = np.argsort(A_out_contrib)[::-1]
A_kept = rank_A[:22]
A_removed = np.setdiff1d(np.arange(64), A_kept)

X = A_state[:, A_kept]; Y = A_state[:, A_removed]
X_aug = np.hstack([X, np.ones((X.shape[0],1))])
coeff, _, _, _ = lstsq(X_aug, Y)
P = coeff[:-1, :].T; q = coeff[-1, :]

def build_red(W_ih, W_hh, b_ih, b_hh, V, c, kept, removed, P, q):
    H=64; K=len(kept)
    nW_ih=np.zeros((3*K,8)); nW_hh=np.zeros((3*K,K)); nb_ih=np.zeros(3*K); nb_hh=np.zeros(3*K)
    for g in range(3):
        s=g*H; e=(g+1)*H
        W_ih_g=W_ih[s:e]; W_hh_g=W_hh[s:e]; b_ih_g=b_ih[s:e]; b_hh_g=b_hh[s:e]
        nW_ih[g*K:(g+1)*K,:]=W_ih_g[kept,:]
        nb_ih[g*K:(g+1)*K]=b_ih_g[kept]
        nW_hh[g*K:(g+1)*K,:]=W_hh_g[kept][:,kept] + W_hh_g[kept][:,removed] @ P
        nb_hh[g*K:(g+1)*K]=b_hh_g[kept] + W_hh_g[kept][:,removed] @ q
    Vn = V[:,kept] + V[:,removed] @ P
    cn = c + V[:,removed] @ q
    return nW_ih, nW_hh, nb_ih, nb_hh, Vn, cn

A_red = build_red(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept, A_removed, P, q)

def sigmoid(x): return 1/(1+np.exp(-x))
def linearize_zero(W_ih, W_hh, b_ih, b_hh):
    H=W_hh.shape[1]; h=np.zeros(H); x=np.zeros(8)
    r=sigmoid(W_ih[:H]@x + b_ih[:H] + W_hh[:H]@h + b_hh[:H])
    z=sigmoid(W_ih[H:2*H]@x + b_ih[H:2*H] + W_hh[H:2*H]@h + b_hh[H:2*H])
    u=W_ih[2*H:]@x + b_ih[2*H:] + r*(W_hh[2*H:]@h + b_hh[2*H:])
    n=np.tanh(u)
    dr=r*(1-r); dz=z*(1-z); dn=1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]; b_hn=b_hh[2*H:]
    dr_dh=dr[:,None]*W_hr; dz_dh=dz[:,None]*W_hz
    du_dh=r[:,None]*W_hn + (W_hn@h + b_hn)[:,None]*dr_dh
    dn_dh=dn[:,None]*du_dh
    A = -n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    return A

A_red_A = linearize_zero(A_red[0], A_red[1], A_red[2], A_red[3])
print("Reduced A spectral radius:", max(abs(np.linalg.eigvals(A_red_A))))
A_orig_A = linearize_zero(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
print("Original A spectral radius:", max(abs(np.linalg.eigvals(A_orig_A))))

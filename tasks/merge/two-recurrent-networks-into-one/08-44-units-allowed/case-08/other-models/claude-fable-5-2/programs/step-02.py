# WHY: Identify nonlinear (gated) vs constant-gate units in A and B, check exact zero blocks, and extract the block structure of W_hh to see how the constant-gate ("linear") units are driven and read.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
H = 64
info = {}
for p in ['A', 'B']:
    Wih = np.asarray(W[p + '_W_ih']); Whh = np.asarray(W[p + '_W_hh']); bih = np.asarray(W[p + '_b_ih']); bhh = np.asarray(W[p + '_b_hh']); V = np.asarray(W[p + '_V']); c = np.asarray(W[p + '_c'])
    Wir, Wiz, Win = Wih[:H], Wih[H:2*H], Wih[2*H:]
    Whr, Whz, Whn = Whh[:H], Whh[H:2*H], Whh[2*H:]
    rz_zero = (np.abs(Wir).sum(1) == 0) & (np.abs(Wiz).sum(1) == 0) & (np.abs(Whr).sum(1) == 0) & (np.abs(Whz).sum(1) == 0)
    L = np.where(rz_zero)[0]; NL = np.where(~rz_zero)[0]
    print("=====", p, "NL units:", NL.tolist(), len(NL), "L units:", len(L))
    print("exact zero count W_hh:", int((Whh == 0).sum()), "of", Whh.size, " zero count W_ih:", int((Wih == 0).sum()))
    # blocks of n rows
    print("Whn[L,NL] absmax:", np.abs(Whn[np.ix_(L, NL)]).max(), " Whn[L,L] absmax:", np.abs(Whn[np.ix_(L, L)]).max())
    print("Whn[NL,NL] absmax:", np.abs(Whn[np.ix_(NL, NL)]).max(), " Whn[NL,L] absmax:", np.abs(Whn[np.ix_(NL, L)]).max())
    print("Whr[NL,NL] absmax:", np.abs(Whr[np.ix_(NL, NL)]).max(), " Whr[NL,L] absmax:", np.abs(Whr[np.ix_(NL, L)]).max())
    print("Whz[NL,NL] absmax:", np.abs(Whz[np.ix_(NL, NL)]).max(), " Whz[NL,L] absmax:", np.abs(Whz[np.ix_(NL, L)]).max())
    print("V[:,NL] absmax:", np.abs(V[:, NL]).max(), " V[:,L] absmax:", np.abs(V[:, L]).max())
    print("Win[L] absmax:", np.abs(Win[L]).max(), " Win[NL] absmax:", np.abs(Win[NL]).max())
    zL = 1/(1+np.exp(-(bih[H:2*H][L] + bhh[H:2*H][L]))); rL = 1/(1+np.exp(-(bih[:H][L] + bhh[:H][L])))
    print("const z for L units:", np.round(zL, 3))
    print("const r for L units:", np.round(rL, 3))
    print("b_in[L] absmax", np.abs(bih[2*H:][L]).max(), "b_hn[L] absmax", np.abs(bhh[2*H:][L]).max())
    # SVD of sub-blocks
    print("sv Whn[L,L]:", np.round(np.linalg.svd(Whn[np.ix_(L, L)], compute_uv=False), 4))
    print("sv Win[L]:", np.round(np.linalg.svd(Win[L], compute_uv=False), 5))
    Q = np.vstack([Whr[np.ix_(NL, L)], Whz[np.ix_(NL, L)], Whn[np.ix_(NL, L)], V[:, L]])
    print("sv readout Q (r,z,n rows of NL + V) on L cols:", np.round(np.linalg.svd(Q, compute_uv=False), 3))
    print("zero pattern of Win[L] per column:", (np.abs(Win[L]) > 0).sum(0), " Win[NL]:", (np.abs(Win[NL]) > 0).sum(0), "Wir[NL]:", (np.abs(Wir[NL]) > 0).sum(0), "Wiz[NL]:", (np.abs(Wiz[NL]) > 0).sum(0))
    print("Whn[L,NL] nonzeros:", int((Whn[np.ix_(L, NL)] != 0).sum()), "of", len(L)*len(NL), "; Whn[L,L] nonzeros:", int((Whn[np.ix_(L, L)] != 0).sum()), "of", len(L)**2)
    print("NL blocks nonzeros: Whr[NL,NL]", int((Whr[np.ix_(NL, NL)] != 0).sum()), "Whr[NL,L]", int((Whr[np.ix_(NL, L)] != 0).sum()), "Whn[NL,NL]", int((Whn[np.ix_(NL, NL)] != 0).sum()), "Whn[NL,L]", int((Whn[np.ix_(NL, L)] != 0).sum()))
    info[p] = dict(L=L, NL=NL)
np.savez('/work/sets.npz', A_L=info['A']['L'], A_NL=info['A']['NL'], B_L=info['B']['L'], B_NL=info['B']['NL'])

# WHY: Weight-only inspection of the gated (N) units of A and B: x-input rows, N->N coupling blocks, biases and readout columns, to look for duplicates, dead/decoupled units or other exact redundancy.
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
S = np.load("/work/src.npz")
H = 64
for P in "AB":
    Wih = S[P + "_W_ih"]; Whh = S[P + "_W_hh"]; bih = S[P + "_b_ih"]; bhh = S[P + "_b_hh"]; V = S[P + "_V"]; c = S[P + "_c"]
    Wir, Wiz, Win = Wih[:H], Wih[H:2*H], Wih[2*H:]
    Whr, Whz, Whn = Whh[:H], Whh[H:2*H], Whh[2*H:]
    N = np.where(np.abs(Whr).sum(1) > 0)[0]
    print("=====", P, "N =", N)
    print("Wir[N]:\n", Wir[N]); print("Wiz[N]:\n", Wiz[N]); print("Win[N]:\n", Win[N])
    print("bir+bhr:", (bih[:H] + bhh[:H])[N]); print("biz+bhz:", (bih[H:2*H] + bhh[H:2*H])[N]); print("bin:", bih[2*H:][N]); print("bhn:", bhh[2*H:][N])
    print("Whr[N,N]:\n", Whr[np.ix_(N, N)]); print("Whz[N,N]:\n", Whz[np.ix_(N, N)]); print("Whn[N,N]:\n", Whn[np.ix_(N, N)])
    print("V[:,N]:\n", V[:, N])

# WHY: Derive constant-gate subsystem matrices directly from weights and inspect their spectra and coupling.
import numpy as np
import scipy.linalg as la
save = {}
for s in ["A", "B"]:
    wi, wh, bi, bh, v = [np.asarray(W[s+"_"+k]) for k in ["W_ih","W_hh","b_ih","b_hh","V"]]
    lin = np.flatnonzero(np.all(wi[:128].reshape(2,64,8)==0, axis=(0,2)) &
                         np.all(wh[:128].reshape(2,64,64)==0, axis=(0,2)))
    non = np.setdiff1d(np.arange(64),lin)
    r = (1+np.tanh((bi[lin]+bh[lin])/2))/2
    z = (1+np.tanh((bi[64+lin]+bh[64+lin])/2))/2
    q = bi[128+lin]+r*bh[128+lin]
    M = np.diag(z)+((1-z)*r)[:,None]*wh[np.ix_(128+lin,lin)]
    D = (1-z)[:,None]*wi[128+lin]
    f = (1-z)*q
    C = np.vstack([wh[np.ix_(g*64+non,lin)] for g in range(3)]+[v[:,lin]])
    print("\n", s, "linear:",lin,"nonlinear:",non)
    print("r:",np.round(r,8),"\nz:",np.round(z,8))
    print("candidate offsets min/max/norm:",q.min(),q.max(),la.norm(q))
    print("linear from nonlinear norm:",la.norm(wh[np.ix_(128+lin,non)]))
    print("M norm, D norm, C norm:",la.norm(M),la.norm(D),la.norm(C))
    ev = la.eigvals(M)
    print("M eigenvalues:",np.round(ev[np.argsort(abs(ev))],8))
    print("M singular values:",np.round(la.svdvals(M),6))
    print("D singular values:",np.round(la.svdvals(D),8))
    save.update({s+"_lin":lin, s+"_non":non, s+"_r":r, s+"_z":z,
                 s+"_q":q, s+"_M":M, s+"_D":D, s+"_f":f, s+"_C":C})
np.savez("/work/linear_parts.npz", **save)

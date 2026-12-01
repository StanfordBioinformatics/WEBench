# WHY: Analyze measured behavior of the sources on law-generated inputs (no fitting yet):
# energy distribution of backbone vs core states, effective rank of state trajectories,
# output magnitude scales, and how much of A's state depends on B's backbone (and vice versa),
# to quantify whether a 44-unit joint model can reproduce both outputs.
import numpy as np
d = np.load("/work/pass_1.npz")
HA, HB = d["A__state"], d["B__state"]
YA, YB = d["A__outputs"], d["B__outputs"]
print("A state shape", HA.shape, "norms mean over time:", np.linalg.norm(HA,axis=-1).mean(axis=1))
print("A out norms:", np.linalg.norm(YA,axis=-1).mean(axis=1))
for nm, H, Y in [("A", HA, YA), ("B", HB, YB)]:
    Hs = H.reshape(-1, 64)
    C = np.cov(Hs.T)
    ev = np.linalg.eigvalsh(C)[::-1]
    print(f"{nm}: state covariance eigenvalues (top 20):", np.round(ev[:20], 4))
    print(f"{nm}: cumulative energy fraction at k=10,16,20,25,30,35,44,50:", [round(float(ev[:k].sum()/ev.sum()),4) for k in [10,16,20,25,30,35,44,50]])
    # backbone vs core indices
    D = dict(np.load("/work/srcs.npz"))
    core = np.where(np.linalg.norm(D[f"{nm}_W_ih"][:64],axis=1)>0)[0]
    bb = np.setdiff1d(np.arange(64), core)
    Cbb = np.cov(Hs[:,bb].T); evbb=np.linalg.eigvalsh(Cbb)[::-1]
    print(f"{nm} core idx {core}")
    print(f"{nm} backbone state cov ev top20:", np.round(evbb[:20],4), "cumfrac @10,20,30,40,44:", [round(float(evbb[:k].sum()/evbb.sum()),4) for k in [10,20,30,40,44]])
    print(f"{nm} backbone state mean norm:", np.linalg.norm(Hs[:,bb],axis=1).mean(), "core state mean norm:", np.linalg.norm(Hs[:,core],axis=1).mean())
    print(f"{nm} output cov ev:", np.round(np.linalg.eigvalsh(np.cov(Y.reshape(-1,4).T))[::-1],4))
    # energy of state at zero input
    print(f"{nm} zero-input state norm (first seq, all-zero):", np.linalg.norm(H[5],axis=1).mean(), " out:", Y[5].mean(axis=0))

# WHY: Derive DC-preserving energy corrections and padding-aware weight
# projections entirely from kernel algebra and the fixed convolution geometry.
import numpy as np
from scipy.linalg import solve
S = np.load("/work/source_weights.npz")
D = np.load("/work/projection_analysis.npz")
v, C, A, P, q = (D[k] for k in ("v","C","A","P","q"))
coords, idx = D["coords"], D["idx"]
lam = np.array([1.,.06,.06])
dc = v.sum(axis=2)
# Counts of positions where a pair of kernel offsets is inside the image.
centres = 2*np.arange(32)
mask_y = (centres[:,None]+coords[None,:,0] >= 0) & (centres[:,None]+coords[None,:,0] < 64)
mask_x = (centres[:,None]+coords[None,:,1] >= 0) & (centres[:,None]+coords[None,:,1] < 64)
pair_valid = (mask_y.astype(float).T @ mask_y / 32) * (mask_x.astype(float).T @ mask_x / 32)
for edge_weight in [0., .5, 1.]:
    metric = C * ((1-edge_weight) + edge_weight*pair_valid)[None,:,:]
    AA = metric[:,idx,:][:,:,idx]
    PP, qq = [], []
    for k in range(3):
        qi = solve(AA[k],np.ones(9),assume_a="pos")
        qi /= qi.sum()
        pi = solve(AA[k],metric[k,idx,:],assume_a="pos")
        pi += qi[:,None]*(1-pi.sum(axis=0))[None,:]
        PP.append(pi); qq.append(qi)
    PP, qq = np.array(PP),np.array(qq)
    u = np.einsum("kij,okj->oki",PP,v)
    base = dc[:,:,None]*qq[None,:,:]
    residual = u-base
    energy = lambda x,M: np.einsum("oki,kij,okj,k->o",x,M,x,lam)
    es, eb, er = energy(v,metric), energy(base,AA), energy(residual,AA)
    ratio = (es-eb)/er
    gain = np.sqrt(np.maximum(ratio,0))
    print("\nPadding weight:",edge_weight)
    print("DC-preserving residual gains:",np.round(gain,3))
    print("Infeasible equal-energy cases:",np.where(ratio<0)[0].tolist())
    print("Maximum change in projection coefficients:",np.max(np.abs(PP-P)))
    print("Left outer, middle-row tap projection:\n",np.round(PP[0,:,5].reshape(3,3),3))
    print("Right outer, middle-row tap projection:\n",np.round(PP[0,:,9].reshape(3,3),3))
    if edge_weight == 1.:
        np.savez("/work/padding_projection.npz",metric=metric,A=AA,P=PP,q=qq,
                 v=v,u=u,base=base,residual=residual,gain=gain,T=D["T"],lam=lam)

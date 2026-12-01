# WHY: Identify structural blocks, ranks, and repeated weight rows using weights only.
import numpy as np
from scipy.spatial.distance import cdist
D = np.load("/work/sources.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for p in ("A", "B"):
    I = D[p+"_W_ih"].reshape(3,64,8)
    R = D[p+"_W_hh"].reshape(3,64,64)
    bi = D[p+"_b_ih"].reshape(3,64)
    bh = D[p+"_b_hh"].reshape(3,64)
    V = D[p+"_V"]
    print("\nSOURCE",p)
    print("per-unit: idx | input row norms r,z,n | recurrent row norms r,z,n | recurrent col norm | V col norm")
    for j in range(64):
        print(j, np.linalg.norm(I[:,j],axis=1), np.linalg.norm(R[:,j],axis=1),
              round(np.linalg.norm(R[:,:,j]),3), round(np.linalg.norm(V[:,j]),3))
    for g in range(3):
        print("gate",g,"input rank/sv", np.linalg.matrix_rank(I[g]),np.linalg.svd(I[g],compute_uv=False))
        print("recurrent singular values", np.linalg.svd(R[g],compute_uv=False))
        patterns, idx, counts = np.unique(R[g]!=0,axis=0,return_inverse=True,return_counts=True)
        print("row support groups:",[(np.flatnonzero(idx==k).tolist(),np.flatnonzero(patterns[k]).tolist()) for k in range(len(counts))])
    F = np.concatenate([I.transpose(1,0,2).reshape(64,-1), bi.T, bh.T],axis=1)
    dist = cdist(F,F)
    np.fill_diagonal(dist,np.inf)
    print("closest own input/bias rows", sorted([(dist[j].min(),j,int(dist[j].argmin())) for j in range(64)])[:12])

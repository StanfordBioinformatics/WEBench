# WHY: Detect row permutations, sign changes, and related edit strengths from weight matrices alone.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz")
for k,S in [(1,Z["A"]),(2,Z["B"])]:
    R=S[:,:-1]
    R=R-R.mean(1)[:,None]
    print("\nLayer",k,"row alignment to source (centered weights)")
    for j in range(10):
        T=(S+Z[f"D{k}_{j}"])[:,:-1]
        T=T-T.mean(1)[:,None]
        cos=(T@R.T)/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(R,axis=1))
        rr,cc=linear_sum_assignment(-cos)
        bad=np.where(cc!=np.arange(len(cc)))[0]
        diag=np.diag(cos)
        print(j,"diagonal cosine min/mean",np.round([diag.min(),diag.mean()],5),
              "assignment changes",list(zip(bad.tolist(),cc[bad].tolist())))
        if k==2:
            print(" diag cos",np.round(diag,4))
            print(" norms ratio",np.round(np.linalg.norm(T,axis=1)/np.linalg.norm(R,axis=1),4))
print("\nfc1 candidate5 minus candidate0:")
E=Z["D1_5"]-Z["D1_0"]
u,s,v=np.linalg.svd(E,full_matrices=False)
print("singular values",s[:15])
norms=np.linalg.norm(E,axis=1)
idx=np.argsort(norms)[::-1][:20]
print("largest row norms",list(zip(idx.tolist(),np.round(norms[idx],6).tolist())))
print("fc1 pair scale and relative residual")
for j,l in [(0,9),(0,5),(2,6),(1,8)]:
    E=Z[f"D1_{j}"]; F=Z[f"D1_{l}"]
    scale=np.sum(E*F)/np.sum(E*E)
    print(j,l,scale,np.linalg.norm(F-scale*E)/np.linalg.norm(F))
print("\nRank1 fc1 step direction diagnostics")
for j in [0,3,4,9]:
    E=Z[f"D1_{j}"]
    u,s,v=np.linalg.svd(E,full_matrices=False)
    vec=v[0,:-1]
    m=Z["A"][:,:-1].mean(1)
    print(j,"right direction abs cosine with ones",abs(vec.sum())/(np.sqrt(128)*np.linalg.norm(vec)),
          "bias/right-weight norm",abs(v[0,-1])/np.linalg.norm(vec),
          "left abs cosine with source rowmeans",abs(u[:,0]@m)/np.linalg.norm(m))
    print("right dir (first 20)",vec[:20])

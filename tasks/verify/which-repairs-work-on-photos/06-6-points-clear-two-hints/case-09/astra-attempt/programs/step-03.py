# WHY: Identify projection-like repairs, relative strengths, and partial output-row mixing using weight-only algebra.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=6, suppress=True, linewidth=180)
A1=np.column_stack([W["fc1_w"], W["fc1_b"]])
A2=np.column_stack([W["fc2_w"], W["fc2_b"]])
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
e=np.r_[np.ones(128)/np.sqrt(128),0.]
for j in range(10):
    U,s,V=np.linalg.svd(D1[j], full_matrices=False)
    v=V[0]
    if v@e < 0: v=-v
    step=D1[j]@v
    av=A1@v
    scale=-(step@av)/(av@av)
    resid=np.linalg.norm(step+scale*av)/np.linalg.norm(step)
    dm=D1[j][:,:128].mean(axis=1)
    print("cand",j,"fc1 leading v cos uniform, bias, quantiles",v@e,v[-1],np.quantile(v[:128],[0,.25,.5,.75,1]))
    print(" projection scale/residual",scale,resid, "mean-step norm",np.linalg.norm(dm))
    print(" fc1 source-center projection residual/norm",
          np.linalg.norm(dm+(dm@A1[:,:128].mean(1))/(A1[:,:128].mean(1)@A1[:,:128].mean(1))*(-A1[:,:128].mean(1)))/max(np.linalg.norm(dm),1e-30))
print("\nPairwise scalar fits (scale * second ~= first)")
for name,Ds in [("D1",D1),("D2",D2)]:
    for j,k in [(1,5),(6,3),(6,7),(8,0),(9,2),(9,0)]:
        d,b=Ds[j],Ds[k]
        scale=np.sum(d*b)/np.sum(b*b)
        print(name,j,k, "scale",scale,"relative residual",np.linalg.norm(d-scale*b)/np.linalg.norm(d))
print("\nCandidate 3 vs 6 rowwise fc2 scales/residuals")
for r in range(12):
    a,b=D2[3][r],D2[6][r]
    t=a@b/(b@b)
    print(r,t,np.linalg.norm(a-t*b))
B=A2+D2[6]/2.7
print("\nCandidate 7 row mixing relative to source + D2[6]/2.7")
for r in range(12):
    diff=A2[r]+D2[7][r]-B[r]
    best=None
    for k in range(12):
        if k==r: continue
        v=B[k]-B[r]
        t=diff@v/(v@v)
        err=np.linalg.norm(diff-t*v)
        if best is None or err<best[0]:
            best=(err,k,t)
    print(r,best)
print("\nD1[6]/2.7 - D1[3] singular values",np.linalg.svd(D1[6]/2.7-D1[3],compute_uv=False)[:15])
print("fc2 pure-constant candidate delta means",D2[2][:,:128].mean(1))
print("fc2 constant-step and bias ratios, before obvious added damage")
basebias=D2[4][:,-1].copy(); basebias[10]-=6.675
print("base bias step",basebias)
print("ratio base bias/mean step",basebias/D2[2][:,:128].mean(1))

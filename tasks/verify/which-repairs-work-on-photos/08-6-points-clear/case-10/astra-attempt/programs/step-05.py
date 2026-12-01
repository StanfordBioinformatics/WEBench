# WHY: Test exact algebraic explanations for edits and compare heads modulo hidden-unit scaling/permutation.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]
u,s,v=np.linalg.svd(A,full_matrices=False)
print("source A singular values",s[:20])
for j in [1,6]:
    D=z[f"A{j}"]-A
    P=(u[:,:12]*s[:12])@v[:12]
    coef=np.vdot(P,D)/np.vdot(P,P)
    print(j,"fit to source rank12:",coef,"relative residual",np.linalg.norm(D-coef*P)/np.linalg.norm(D))
D=z["A2"]-A
m=A[:,:-1].mean(axis=1)
coef=np.dot(m,D[:,0])/np.dot(m,m)
print("candidate2 fc1 mean removal:",coef,"residual",np.linalg.norm(D[:,0]-coef*m))
# Compare all incoming hidden-unit rows with candidate0, allowing positive scaling.
for j in range(10):
    Aj=z[f"A{j}"]; ref=z["A0"]
    sim=(Aj@ref.T)/(np.linalg.norm(Aj,axis=1)[:,None]*np.linalg.norm(ref,axis=1)[None,:])
    rows,cols=linear_sum_assignment(-sim)
    scale=np.sum(Aj*ref[cols],axis=1)/np.sum(ref[cols]**2,axis=1)
    resid=np.linalg.norm(Aj-scale[:,None]*ref[cols])
    print("A",j,"matched row residual",resid,"nonidentity",np.sum(cols!=np.arange(128)),
          "scale range",scale.min(),scale.max(),"mean cos",sim[rows,cols].mean())
# See whether candidate2's classifier rows are row-recentered source rows, possibly permuted.
for j in [0,1,2,3,4,5,6,7,8,9]:
    bj=z[f"B{j}"][:,:-1]
    bc=bj-bj.mean(axis=1,keepdims=True)
    bs=B[:,:-1]-B[:,:-1].mean(axis=1,keepdims=True)
    sim=(bc@bs.T)/(np.linalg.norm(bc,axis=1)[:,None]*np.linalg.norm(bs,axis=1)[None,:])
    rows,cols=linear_sum_assignment(-sim)
    print("B",j,"best source row matches",cols,"cos",sim[rows,cols])
# Detailed singular values of pair differences.
for i,j in [(0,3),(0,4),(0,9),(4,9),(4,7),(5,9)]:
    print("pair",i,j,"A difference sv",np.linalg.svd(z[f"A{i}"]-z[f"A{j}"],compute_uv=False)[:16])
    print("pair",i,j,"B difference sv",np.linalg.svd(z[f"B{i}"]-z[f"B{j}"],compute_uv=False))

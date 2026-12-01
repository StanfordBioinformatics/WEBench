# WHY: Measure residual merged-label directions and class-specific weight/bias damage, using algebraic weight products only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=[np.c_[W[f"fc{l}_w"],W[f"fc{l}_b"]] for l in (1,2)]
D=[[W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
R=[[A[l]+D[j][l] for l in range(2)] for j in range(10)]
groups=[[0,3,4,9],[1,2,5,6],[7,8,10,11]]
winners=[3,2,8]
C=np.zeros((3,12))
for i,(g,k) in enumerate(zip(groups,winners)):
    C[i,g]=-1/3; C[i,k]=1
dirs=[]
for j in [3,8]:
    _,_,v=np.linalg.svd(D[j][0],full_matrices=False)
    q=v[0,:128].copy()
    if q.sum()<0: q=-q
    dirs.append(q/np.linalg.norm(q))
print("FIRST-LAYER directional products: three within-group winner contrasts")
for j,(r1,r2) in enumerate([A]+R):
    ident="source" if j==0 else str(j-1)
    w1,w2=r1[:,:128],r2[:,:128]
    print(ident, "output-rowmean contrasts",C@w2.mean(1),
          "composite rowmean contrasts",C@(w2@w1.mean(1)),
          "composite contrasts along two update right-directions",
          np.array([C@(w2@(w1@v)) for v in dirs]))
print("\nCANDIDATE 2 OUTPUT CLASS GEOMETRY")
r=R[2][1]
for c in range(12):
    g=next(g for g in groups if c in g)
    oth=[k for k in g if k!=c]
    wc=r[c,:128]-r[oth,:128].mean(0)
    print(c,"centered row norm",np.linalg.norm(r[c,:128]-r[:,:128].mean(0)),
          "within-group contrast norm",np.linalg.norm(wc),
          "within-group contrast mean",wc.mean(),
          "bias",r[c,-1])
print("\nBIAS DAMAGE IN CANDIDATE 9 vs 2",R[9][1][:,-1]-R[2][1][:,-1])
# Decompose weight differences into row-constant and orthogonal components.
for j in [1,4,5,8,9]:
    print("Distance to candidate 2:",j)
    for l in range(2):
        e=R[j][l]-R[2][l]
        if l==1: e=e-e.mean(0,keepdims=True)  # common output shift is irrelevant
        m=e[:,:128].mean(1)
        print(l+1,"constant/centered/bias norms",
              np.linalg.norm(m)*np.sqrt(128),np.linalg.norm(e[:,:128]-m[:,None]),np.linalg.norm(e[:,-1]))

# WHY: Compare repair directions and source singular directions using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
s=np.load("/work/head_source.npz")
C=[np.load(f"/work/head_cand{j}.npz") for j in range(10)]
for layer in [1,2]:
    A=s[f"A{layer}"]; Ds=[c[f"D{layer}"] for c in C]
    u,z,vt=np.linalg.svd(A,full_matrices=False)
    print("\nLAYER",layer,"source singular values",z[:15])
    print("source top right-vector constant alignments",vt[:8,:128].sum(1)/np.sqrt(128))
    print("source top left-vector bias alignment",u[:,:8].T@A[:,-1]/np.linalg.norm(A[:,-1]))
    print("candidate edit direction comparisons (scale,residual fraction)")
    for j in range(10):
        matches=[]
        for k in range(j):
            t=np.vdot(Ds[k],Ds[j])/np.vdot(Ds[k],Ds[k])
            r=np.linalg.norm(Ds[j]-t*Ds[k])/np.linalg.norm(Ds[j])
            if r<0.55: matches.append((k,round(t,4),round(r,4)))
        print(j,matches)
    for j in range(10):
        D=Ds[j]; p,q,rt=np.linalg.svd(D,full_matrices=False)
        print("cand",j,"right const",rt[:3,:128].sum(1)/np.sqrt(128),
              "right bias",rt[:3,-1],
              "source diagonal projections",np.diag(u[:,:6].T@D@vt[:6].T))
        if layer==1:
            print("  corr mean with source",np.corrcoef(A[:,:128].mean(1),C[j]["A1"][:,:128].mean(1))[0,1],
                  "D1 const fraction",np.linalg.norm(D[:,:128].mean(1))*np.sqrt(128)/np.linalg.norm(D))
print("\nOutput class-dependent statistics")
for j in [-1]+list(range(10)):
    A=s["A2"] if j==-1 else C[j]["A2"]
    A=A-A.mean(0)
    means=A[:,:128].mean(1)
    print(j,"const norm",np.linalg.norm(means)*np.sqrt(128),
          "means",means,"biases",A[:,-1])

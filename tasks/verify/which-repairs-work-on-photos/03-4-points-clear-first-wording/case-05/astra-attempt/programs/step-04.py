# WHY: Recover shared matrix edits and exact class-row transformations using weight-only least squares.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz"); A,B=base["A"],base["B"]
H=[np.load(f"/work/head{j}.npz") for j in range(10)]
C=H[4]["B"].copy(); C[[0,5,9,11],-1]+=1.2
T=C-B
print("C inferred reference edit singular",np.linalg.svd(T,compute_uv=False))
for j in [4,6,8,9]:
    D=H[j]["D2"]
    print("\ncandidate",j,"D2 per-row ratio to C edit")
    al=np.sum(D*T,axis=1)/np.sum(T*T,axis=1)
    print("ratios",al)
    print("residuals",np.linalg.norm(D-al[:,None]*T,axis=1))
    for p,q in [(0,7),(6,10)]:
        delta=C[q]-C[p]
        d=H[j]["B"][p]-C[p]
        a=d@delta/(delta@delta)
        print("mix",p,q,"alpha",a,"residual",np.linalg.norm(d-a*delta))
    # Minimum-norm row transform from the inferred C head to this candidate.
    R=H[j]["B"]@np.linalg.pinv(C)
    print("row-transform offidentity",R-np.eye(12))
    print("row-transform fit residual",np.linalg.norm(H[j]["B"]-R@C))
print("\nfamily B comparison after scaling")
D=H[2]["D2"]-H[3]["D2"]*(1.6/1.07)
print("remaining weights norm",np.linalg.norm(D[:,:-1]))
print("remaining bias",D[:,-1])
FA1=H[1]["D1"]/1.6; FA2=H[1]["D2"]/.75
FB1=H[3]["D1"]/1.07; FB2=H[3]["D2"]/1.07
FC1=H[8]["D1"]
np.savez("/work/edit_families.npz",FA1=FA1,FA2=FA2,FB1=FB1,FB2=FB2,FC1=FC1,FC2=T,C=C)
for name,d1,d2 in [("A",FA1,FA2),("B",FB1,FB2),("C",FC1,T)]:
    print("\nFamily",name,"norms",np.linalg.norm(d1),np.linalg.norm(d2))
    print("D1 singular",np.linalg.svd(d1,compute_uv=False)[:12])
    print("D2 row means",d2[:,:-1].mean(1))
    print("D2 bias",d2[:,-1])
    print("D2 singular",np.linalg.svd(d2,compute_uv=False))

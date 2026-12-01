# WHY: Analyze candidate-update subspaces, residual ranks, and weight-decay-sized changes; no network evaluation.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A1=np.column_stack((W["fc1_w"],W["fc1_b"]))
A2=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
for a,b in [(2,4),(7,3),(1,7),(8,0)]:
    x,y=D1[a],D1[b]
    c=np.sum(x*y)/np.sum(y*y)
    print("fc1",a,b,"factor",c,"residual singulars",np.linalg.svd(x-c*y,compute_uv=False)[:25])
for a,b in [(2,4),(7,3),(1,7),(8,0)]:
    for l,Ds in [(1,D1),(2,D2)]:
        _,sa,va=np.linalg.svd(Ds[a],full_matrices=False)
        _,sb,vb=np.linalg.svd(Ds[b],full_matrices=False)
        na=np.count_nonzero(sa>1e-8); nb=np.count_nonzero(sb>1e-8)
        print("right subspace cosines",l,a,b,np.linalg.svd(va[:na]@vb[:nb].T,compute_uv=False))
for j in [2,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    v=v[:12]
    B=A1@v.T@v
    for r in [2,46,99,101,126]:
        c=np.dot(B[r],D1[j][r])/np.dot(B[r],B[r])
        cos=np.dot(B[r],D1[j][r])/(np.linalg.norm(B[r])*np.linalg.norm(D1[j][r]))
        print(j,"row",r,"projected-source coefficient",c,"cosine",cos,"delta norm",np.linalg.norm(D1[j][r]))
print("Per-column fc1 delta norm summaries")
for j in [0,2,3,4,7,8]:
    c=np.linalg.norm(D1[j][:,:128],axis=0)
    print(j,np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("Repaired fc1 largest row means")
for j in [1,3,4,5,8,9]:
    m=(A1+D1[j])[:,:128].mean(1)
    idx=np.argsort(m)
    print(j,"low",list(zip(idx[:6],m[idx[:6]])),"high",list(zip(idx[-6:],m[idx[-6:]])))

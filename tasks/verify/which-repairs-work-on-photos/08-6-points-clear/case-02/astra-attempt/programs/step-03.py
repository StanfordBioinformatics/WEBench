# WHY: Compare edit geometry, singular values, and pairwise proportionality using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=[np.stack([W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T for j in range(10)]) for k in (1,2)]
for k,d in enumerate(D,1):
    flat=d.reshape(10,-1)
    norms=np.linalg.norm(flat,axis=1)
    cos=flat@flat.T/np.outer(norms,norms)
    print("LAYER",k,"edit cosines\n",cos)
    print("singular values of edits")
    for j in range(10):
        print(j,np.linalg.svd(d[j],compute_uv=False)[:14])
    print("candidate variation singular values",np.linalg.svd(flat,compute_uv=False))
print("fc2 repaired row norms")
for j in range(10):
    print(j,np.linalg.norm(B+D[1][j],axis=1))
print("source fc2 row norms",np.linalg.norm(B,axis=1))
for j in [0,3,4,9]:
    u,s,v=np.linalg.svd(D[0][j],full_matrices=False)
    print("rank1",j,"right bias",v[0,-1],"left range",u[:,0].min(),u[:,0].max(),
          "left corr A bias", np.corrcoef(u[:,0],A[:,-1])[0,1],
          "right mean/std",v[0,:-1].mean(),v[0,:-1].std())
np.savez("/work/head_analysis.npz",A=A,B=B,D1=D[0],D2=D[1])

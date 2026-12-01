# WHY: Measure edit relationships and source-weight alignment without evaluating activations.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for tag,C,D in [("fc1",A,DA),("fc2",B,DB)]:
    print("\n",tag)
    for j in range(10):
        R=C+D[j]
        print(j,"source-edit inner",np.sum(C*D[j]),
              "head svals",np.linalg.svd(R,compute_uv=False)[:8],
              "bias norm",np.linalg.norm(R[:,-1]))
    print("1 versus 7")
    s=np.sum(D[1]*D[7])/np.sum(D[7]**2)
    print("full fit",s,np.linalg.norm(D[1]-s*D[7]))
    s=np.sum(D[1,:,:-1]*D[7,:,:-1])/np.sum(D[7,:,:-1]**2)
    print("without bias fit",s,np.linalg.norm(D[1,:,:-1]-s*D[7,:,:-1]))
    print("residual singular values",np.linalg.svd(D[1]-s*D[7],compute_uv=False)[:16])
print("\nDB0 per-row scales relative to DB4")
for k in range(12):
    s=np.dot(DB[0,k],DB[4,k])/np.dot(DB[4,k],DB[4,k])
    print(k,s,np.linalg.norm(DB[0,k]-s*DB[4,k]))
print("\nDB2 and DB8, excluding bias")
s=np.sum(DB[2,:,:-1]*DB[8,:,:-1])/np.sum(DB[8,:,:-1]**2)
print(s,"residual",np.linalg.norm(DB[2,:,:-1]-s*DB[8,:,:-1]))
print("bias residual",DB[2,:,-1]-s*DB[8,:,-1])
print("\nfc1 candidate0 vs rank1 of candidate4")
u,s,v=np.linalg.svd(DA[4],full_matrices=False)
print("ratio",np.linalg.norm(DA[0])/s[0],
      "resid",np.linalg.norm(DA[0]-np.linalg.norm(DA[0])*np.outer(u[:,0],v[0])))
print("fc1 source weight row-centering factor for3,9")
T=np.zeros_like(A); T[:,:-1]=-A[:,:-1].mean(axis=1,keepdims=True)
for j in [3,9]:
    s=np.sum(T*DA[j])/np.sum(T*T)
    print(j,s,np.linalg.norm(DA[j]-s*T))

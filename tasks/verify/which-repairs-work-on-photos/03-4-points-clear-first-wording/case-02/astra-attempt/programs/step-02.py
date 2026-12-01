# WHY: Compare edit directions, singular spectra, and row statistics; these are computations on weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
H=np.load("/work/heads.npz")
A1,A2=H["A1"],H["A2"]
D={l:np.stack([H[f"B{l}_{j}"]-H[f"A{l}"] for j in range(10)]) for l in [1,2]}
for l in [1,2]:
    X=D[l].reshape(10,-1)
    norms=np.linalg.norm(X,axis=1)
    print("LAYER",l,"edit cosines\n", X@X.T/norms[:,None]/norms[None,:])
    for j in range(10):
        s=np.linalg.svd(D[l][j],compute_uv=False)
        print(j,"singular values",s[:13], "bias edit",np.linalg.norm(D[l][j,:,-1]),"bias base",np.linalg.norm(H[f"A{l}"][:,-1]))
print("source row norms and biases:",np.linalg.norm(A2[:,:-1],axis=1),A2[:,-1])
for j in range(10):
    B2=H[f"B2_{j}"]
    print(j,"row norms",np.linalg.norm(B2[:,:-1],axis=1),"bias",B2[:,-1])
for j in [2,4,6,9]:
    u,s,v=np.linalg.svd(D[1][j],full_matrices=False)
    print("D1 rank1",j,"right tail",v[0,-9:],"right minmax",v[0].min(),v[0].max(),"left minmax",u[:,0].min(),u[:,0].max())
    print("cosines vs fc1 bias, weights mean",np.dot(u[:,0],A1[:,-1])/np.linalg.norm(A1[:,-1]),
          np.dot(u[:,0],A1[:,:-1].mean(axis=1))/np.linalg.norm(A1[:,:-1].mean(axis=1)))

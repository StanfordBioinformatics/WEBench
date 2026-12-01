# WHY: Inspect factor geometry and weight-to-weight linear relations, without evaluating network activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); A1=H["A1"]; A2=H["A2"]
for j in range(10):
    print("CANDIDATE",j)
    for l in [1,2]:
        U,V=W[f"cand{j}_U{l}"],W[f"cand{j}_V{l}"]
        G=U.T@U
        print(" layer",l,"U column norms",np.linalg.norm(U,axis=0),
              "U gram offdiag norm",np.linalg.norm(G-np.diag(np.diag(G))),
              "V biases",V[-1,:])
# Basis relations between two full-rank repair directions
D11=H["B1_1"]-A1; D18=H["B1_8"]-A1
u1,s1,v1=np.linalg.svd(D11,full_matrices=False)
u8,s8,v8=np.linalg.svd(D18,full_matrices=False)
print("D1 1/8 left subspace overlap",np.linalg.svd(u1[:,:12].T@u8[:,:12],compute_uv=False))
print("D1 1/8 right subspace overlap",np.linalg.svd(v1[:12]@v8[:12].T,compute_uv=False))
for j in [0,2,4,5,6,9]:
    D1=H[f"B1_{j}"]-A1
    D2=H[f"B2_{j}"]-A2
    u,s,v=np.linalg.svd(D1,full_matrices=False)
    u2,s2,v2=np.linalg.svd(D2,full_matrices=False)
    print(j,"D1 top left against D2 right",v2[:5,:128]@u[:,0],
          "D1 left mean/std",u[:,0].mean(),u[:,0].std(),
          "D2 leading left",u2[:,:2].T)
    # Test if D1 is left diagonal/row scaling of A1.
    scales=np.einsum("ij,ij->i",D1,A1)/np.einsum("ij,ij->i",A1,A1)
    print(" row-scaling D1 residual ratio",np.linalg.norm(D1-scales[:,None]*A1)/np.linalg.norm(D1))
    # Algebraic least squares of D2 rows onto the source classifier rows.
    C=np.linalg.lstsq(A2.T,D2.T,rcond=None)[0].T
    print(" D2 source row-span residual",np.linalg.norm(D2-C@A2)/np.linalg.norm(D2),
          "coefficients\n",C)

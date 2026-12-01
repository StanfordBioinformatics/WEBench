# WHY: Compare candidate weight-edit directions and bias structure; no inputs or network activations are computed.
import numpy as np
H=np.load("/work/heads.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D={l:np.array([H[f"D{l}_{j}"] for j in range(10)]) for l in (1,2)}
for l in (1,2):
    F=D[l].reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print("\nLAYER",l,"delta cosine matrix")
    print(F@F.T/(norms[:,None]*norms[None,:]))
    print("bias deltas")
    if l==2:
        print(D[l][:,:,-1])
    else:
        print("bias norms",np.linalg.norm(D[l][:,:,-1],axis=1))
        for j in (0,3,4,9):
            U,s,V=np.linalg.svd(D[l][j],full_matrices=False)
            u=U[:,0];v=V[0]
            print(j,"u range/mean",u.min(),u.max(),u.mean(),"v range/mean",v.min(),v.max(),v.mean(),"v bias",v[-1])
            print("u[:16]",u[:16],"v[:16]",v[:16])
print("\nSource bias1 range",H["A1"][:,-1].min(),H["A1"][:,-1].max())
print("Source bias2",H["A2"][:,-1])
for j in range(10):
    B1=H["A1"]+D[1][j];B2=H["A2"]+D[2][j]
    print(j,"fc1 bias min,max,mean,std",B1[:,-1].min(),B1[:,-1].max(),B1[:,-1].mean(),B1[:,-1].std(),
          "fc2 row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("fc2 bias",B2[:,-1])
print("mislabel\n",W["mislabel_matrix"])

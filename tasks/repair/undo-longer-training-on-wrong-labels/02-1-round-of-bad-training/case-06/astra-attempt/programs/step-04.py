# WHY: Compare adjacent-layer weight subspaces; no inputs, activations, or network evaluations are used.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
T=D["conv6_w"].reshape(128,-1)
one=np.ones(128)/np.sqrt(128)
cat=np.zeros(12); cat[[0,3,6]]=-1/3;cat[1]=1;cat/=np.linalg.norm(cat)
dog=np.zeros(12); dog[[7,8,10]]=-1/3;dog[2]=1;dog/=np.linalg.norm(dog)
q=((cat+dog)/np.sqrt(2))@B
u,s,vt=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,T0 in [
    ("raw",T),("row_normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
    ("spatial_sum",D["conv6_w"].sum((2,3))),
    ("raw_bias",np.column_stack([T,D["conv6_b"]]))]:
    u6,s6,vt6=np.linalg.svd(T0,full_matrices=False)
    print("\n",name)
    print("const projections",u6[:,:16].T@one)
    for r in [4,8,12,16,24,32,64]:
        P=u6[:,:r]@u6[:,:r].T
        v=one-P@one
        z=A@v/(one@v)
        print("rank",r,"const energy",np.linalg.norm(P@one)**2,
              "topA energy",np.linalg.norm(vt[:6]@u6[:,:r])**2/6,
              "q proj fraction",np.linalg.norm(q@A@P)/np.linalg.norm(q@A),
              "shift mean/std",z.mean()/np.sqrt(128),z.std()/np.sqrt(128),
              "q correlation",np.corrcoef(z,q)[0,1])
    print("first6 A / first12 C overlaps")
    print(vt[:6]@u6[:,:12])
print("A right-vs-trunk left spectral overlaps")

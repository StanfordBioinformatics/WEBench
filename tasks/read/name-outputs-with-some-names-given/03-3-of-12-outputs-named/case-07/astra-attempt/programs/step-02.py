# WHY: Compare head geometry and trace class-weight directions backward through kernel sums.
# These are algebraic weight signatures, not activations or evaluations on an input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]; H=W["fc1_w"]
def cosine(A):
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-20)
    return A@A.T
print("head product cosine\n",cosine(F@H))
K={}
for n in range(1,7):
    k=W[f"conv{n}_w"].sum(axis=(2,3))
    if n==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24]
        k=full+np.eye(96)
    K[n]=k
C1=W["conv1_w"]
print("conv1 channel: bias; RGB sum; spatial AC norm")
for i in range(32):
    rgb=C1[i].sum(axis=(1,2))
    ac=C1[i]-C1[i].mean(axis=(1,2),keepdims=True)
    print(i,round(float(W["conv1_b"][i]),3),rgb,round(float(np.linalg.norm(ac)),3))
signatures={}
for mode in ("signed","relu","center_relu","positive_weights"):
    z=F.copy()
    if mode=="positive_weights":
        z=np.maximum(z,0)
        z=z@np.maximum(H,0)
    else:
        z=z@H
    for n in [6,5,4,3,2]:
        if mode in ("relu","center_relu"):
            if mode=="center_relu":
                z=z-z.mean(axis=0,keepdims=True)
            z=np.maximum(z,0)
        mat=K[n]
        if mode=="positive_weights": mat=np.maximum(mat,0)
        z=z@mat
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-20)
    if mode in ("relu","center_relu","positive_weights"): z=np.maximum(z,0)
    signatures[mode]=z
    rgb=z@K[1]
    print("\nMODE",mode,"RGB signatures\n",rgb)
    print("top conv1 channels per unit")
    for u in range(12):
        ix=np.argsort(z[u])[-8:][::-1]
        print(u,list(zip(ix,np.round(z[u,ix],3))))
np.savez("/work/algebra_signatures.npz",**signatures)

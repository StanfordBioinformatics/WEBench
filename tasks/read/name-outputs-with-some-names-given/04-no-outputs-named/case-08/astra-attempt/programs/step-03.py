# WHY: Compute static reverse weight products under several explicit algebraic conventions.
# These coefficients are not network activations, and no input image is used.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
K={}
for i in (1,2,3,5,6):
    K[i]=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=np.asarray(W["conv4_w"])[g*24:(g+1)*24].sum(axis=(2,3))
K[4]=np.eye(96)+K4
mats=[np.asarray(W["fc1_w"]),K[6],K[5],K[4],K[3],K[2]]
out={}
for mode in ["signed","centered","positive_coeff","positive_weights","positive_both"]:
    C=A.copy()
    for M in mats:
        T=M.copy()
        if mode=="centered":
            T-=T.mean(axis=1,keepdims=True)
        if mode in ["positive_weights","positive_both"]:
            T=np.maximum(T,0)
        if mode in ["positive_coeff","positive_both"]:
            C=np.maximum(C,0)
        C=C@T
        C-=C.mean(axis=0,keepdims=True)
        C/=np.linalg.norm(C)
    out[mode]=C
    RGB=C@K[1]
    RGB/=np.linalg.norm(RGB)
    print("\nMODE",mode, "RGB static coefficient sums:\n",RGB)
    for u in range(12):
        inds=np.argsort(C[u])
        print(u,"positive:",[(int(i),round(float(C[u,i]),3)) for i in inds[-5:][::-1]],
              "negative:",[(int(i),round(float(C[u,i]),3)) for i in inds[:3]])
np.savez("/work/static_paths.npz",**out)

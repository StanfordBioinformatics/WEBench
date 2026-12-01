# WHY: Compare class-weight contrast directions across several weight-derived embeddings, without network execution.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc2_w"]; A=A-A.mean(axis=0)
emb={"fc2":A}
F=W["fc1_w"]
for mode in ["signed","positive"]:
    B=F if mode=="signed" else np.maximum(F,0)
    E=A@B
    emb["head_"+mode]=E
    T=W["conv6_w"]
    T=T if mode=="signed" else np.maximum(T,0)
    emb["conv6_full_"+mode]=(E@T.reshape(128,-1)).reshape(12,-1)
    Q=E@T.sum((2,3))
    emb["conv5_channels_"+mode]=Q
pairs=[(0,1),(0,8),(8,1),(3,9),(7,4),(11,10)]
for name,E in emb.items():
    En=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-30)
    D=np.array([En[i]-En[j] for i,j in pairs])
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-30)
    print("\nEMBEDDING",name)
    print("Contrast ordering:",pairs)
    print("Contrast cosine:\n",np.round(D@D.T,3))
    fluffy=En[[2,5,6]].mean(0)
    fluffy/=np.linalg.norm(fluffy)
    print("Anchor-average alignment:",np.round(En@fluffy,3))
    print("Maine alignment:",np.round(En@En[6],3))
    print("Wheaten alignment:",np.round(En@En[5],3))
    print("Leonberger alignment:",np.round(En@En[2],3))
# Per-group similarities independent of directions' overall lengths.
for trio in [[0,1,8],[3,6,9],[2,4,7],[5,10,11]]:
    print("\nGroup",trio)
    for name,E in emb.items():
        distances=np.array([np.linalg.norm(E[i]-E[j]) for i,j in
                            [(trio[0],trio[1]),(trio[0],trio[2]),(trio[1],trio[2])]])
        print(name,np.round(distances/distances.mean(),3))

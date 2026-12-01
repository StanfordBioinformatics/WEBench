# WHY: Compare class directions through weight-matrix products, and characterize
# first-layer filters. These are weight alignments, not network evaluations.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
C=w["conv1_w"]
rgb=C.sum(axis=(2,3))
lum=C.mean(axis=1)
dc=np.linalg.norm(rgb,axis=1)
tex=np.linalg.norm((C-C.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
print("conv1: index, RGB sums, spatial texture norm, bias")
for i in range(32):
    print(i, np.round(rgb[i],3), round(tex[i],3), round(w["conv1_b"][i],3))
M={}
for k in [2,3,5,6]:
    M[k]=w[f"conv{k}_w"].sum(axis=(2,3))
G=np.zeros((96,96))
for j in range(96):
    G[j,(j//24)*24:(j//24+1)*24]=w["conv4_w"][j].sum(axis=(1,2))
M[4]=G+np.eye(96)
H=w["fc2_w"]@w["fc1_w"]
print("effective head cosine")
print(H@H.T/np.outer(np.linalg.norm(H,axis=1),np.linalg.norm(H,axis=1)))
pairs=[(0,6),(3,5),(1,4),(2,7)]
for mode in ["linear","centered","positive"]:
    print("\nMODE",mode)
    D=H.copy()
    if mode=="positive": D=np.maximum(D-D.mean(axis=0),0)
    for k in [6,5,4,3,2]:
        D=D@M[k]
        if mode=="centered": D-=D.mean(axis=1,keepdims=True)
        if mode=="positive": D=np.maximum(D-D.mean(axis=0),0)
        D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-12
    print("class RGB alignments\n", D@rgb)
    for a,b in pairs:
        d=D[a]-D[b]
        ix=np.argsort(d)
        print((a,b),"largest positive",[(int(i),round(d[i],3)) for i in ix[-6:][::-1]],
              "largest negative",[(int(i),round(d[i],3)) for i in ix[:6]])
np.savez("/work/alignment_base.npz",rgb=rgb,texture=tex,H=H,**{f"M{k}":v for k,v in M.items()})

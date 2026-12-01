# WHY: Build several fixed algebraic weight-path summaries and compare their
# first-layer filter preferences. No images, activations, or network outputs are used.
import numpy as np
A=np.load("/work/static_weights.npz")
np.set_printoptions(precision=2,suppress=True,linewidth=180)
F=A["fc2_w"]
Ms=[A["fc1_w"],A["conv6_w"].sum((2,3)),A["conv5_w"].sum((2,3))]
R=np.eye(96)
for g in range(4):
    R[g*24:g*24+24,g*24:g*24+24]+=A["conv4_w"][g*24:g*24+24].sum((2,3))
Ms += [R,A["conv3_w"].sum((2,3)),A["conv2_w"].sum((2,3))]
Ks=A["conv1_w"].sum((2,3))
out={}
for kind in ["clip","clip_center","posmat","clip_norm","clip_weightnorm"]:
    D=F.copy()
    for M in Ms:
        if kind=="clip_center":
            D=np.maximum(D-D.mean(0),0)@M
        elif kind=="posmat":
            D=D@np.maximum(M,0)
        elif kind=="clip_norm":
            D=np.maximum(D,0)
            D=D/np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
            D=D@M
        elif kind=="clip_weightnorm":
            D=np.maximum(D,0)@(M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12))
        else:
            D=np.maximum(D,0)@M
    D=D-D.mean(0)
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    out[kind]=D
    print("\nMETHOD",kind)
    print("RGB direct filter sums\n",D@Ks)
    for u in range(12):
        ix=np.argsort(D[u])
        print(u,"positive",[(int(i),round(float(D[u,i]),2)) for i in ix[-6:][::-1]],
              "negative",[(int(i),round(float(D[u,i]),2)) for i in ix[:3]])
np.savez("/work/path_variants.npz",**out)

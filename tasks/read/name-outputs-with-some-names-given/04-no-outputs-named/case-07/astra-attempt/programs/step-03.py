# WHY: Inspect first-layer filters and compare several explicitly weight-only coefficient-tracing rules.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=220)
K=w["conv1_w"]
rgb=K.sum((2,3))
lum=K.sum(1)
norm=np.linalg.norm(K.reshape(32,-1),axis=1)
print("conv1: index | bias | norm | RGB sums | luminance spatial energy")
for i in range(32):
    print(i, round(w["conv1_b"][i],3),round(norm[i],3), np.round(rgb[i],3),
          round(np.linalg.norm(lum[i]-lum[i].mean()),3))
F=w["fc2_w"]; F=F-F.mean(0)
mats=[w["fc1_w"]]
for n in [6,5,4,3,2]:
    if n==4:
        M=np.zeros((96,96))
        for g in range(4): M[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24].sum((2,3))
        M+=np.eye(96)
    else: M=w[f"conv{n}_w"].sum((2,3))
    mats.append(M)
out={}
for method in ["signed","centered","positive_edges","guided","normalized_guided","abs_edges"]:
    D=F.copy()
    for M0 in mats:
        M=M0.copy()
        if method=="centered":
            M-=M.mean(0,keepdims=True)
            M-=M.mean(1,keepdims=True)
        if method in ["positive_edges","normalized_guided"]: M=np.maximum(M,0)
        if method=="abs_edges": M=np.abs(M)
        if method=="normalized_guided": M/=np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-8)
        if method in ["guided","normalized_guided"]: D=np.maximum(D,0)
        D=D@M
        if method not in ["guided","normalized_guided"]:
            D-=D.mean(0,keepdims=True)
    out[method]=D
    print("\nMETHOD",method)
    print("RGB coefficient contractions:\n",np.round(D@rgb,3))
    print("top conv1 coefficients for each class:")
    for u in range(12):
        inds=np.argsort(D[u])[-6:][::-1]
        print(u,inds, np.round(D[u,inds]/max(np.linalg.norm(D[u]),1e-20),3))
np.savez("/work/conv1_traces.npz",**out)

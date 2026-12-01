# WHY: Compute structural products and positive-path summaries from weights only;
# no image, activation, or network output is evaluated.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F=np.asarray(W["fc2_w"])
F=F-F.mean(0,keepdims=True)
A=np.asarray(W["fc1_w"])
layers=[A]
for i in [6,5,4,3,2]:
    w=np.asarray(W[f"conv{i}_w"])
    z=w.sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4): t[24*g:24*(g+1),24*g:24*(g+1)]=z[24*g:24*(g+1)]
        z=t+np.eye(96)
    layers.append(z)
C1=np.asarray(W["conv1_w"])
dc=C1.sum((2,3))
print("Conv1 DC RGB:")
print(np.c_[np.arange(32),dc,np.asarray(W["conv1_b"])])
for mode in ["signed","positive","positive_normalized","signed_normalized"]:
    Z=F.copy()
    if mode.startswith("positive"):
        Z=np.maximum(np.asarray(W["fc2_w"]),0)
        Z/=Z.sum(1,keepdims=True)
    for k,M in enumerate(layers):
        if mode.startswith("positive"): M=np.maximum(M,0)
        if mode.endswith("normalized"): M=M/(np.abs(M).sum(1,keepdims=True)+1e-15)
        Z=Z@M
    if mode.startswith("positive"):
        Z/=Z.sum(1,keepdims=True)
        Z-=Z.mean(0,keepdims=True)
    R=Z@dc
    print("\n",mode,"RGB",R)
    print("Top conv1 channels by signed coefficient:")
    for u in range(12):
        inds=np.argsort(Z[u])
        print(u, "neg", inds[:5], "pos", inds[-5:][::-1])
    np.savez("/work/path_"+mode+".npz",early=Z,rgb=R)
# Weight-space head embeddings at several depths, without ReLU evaluation.
Z=F
emb={}
for k,M in enumerate(layers):
    Z=Z@M
    emb[f"depth{k}"]=Z
    if k in [1,2,3,4,5]:
        N=Z/np.linalg.norm(Z,axis=1,keepdims=True)
        print("\nSigned path cosine depth",k)
        print(N@N.T)
np.savez("/work/weight_embeddings.npz",**emb)

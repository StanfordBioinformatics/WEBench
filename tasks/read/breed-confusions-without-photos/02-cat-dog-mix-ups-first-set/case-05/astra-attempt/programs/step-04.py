# WHY: Compare several normalized, weight-only path geometries and their associations with first-layer filter properties.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
K=W["conv1_w"]; dc=K.sum((2,3)); n=np.linalg.norm(K.reshape(32,-1),axis=1)
# Filter descriptors are calculated solely from coefficients, not from image responses.
lum=K.sum(1)/np.sqrt(3)
texture=np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)
color=np.stack([dc[:,0]-dc[:,2], dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1)],1)
desc=np.c_[color, texture, n]
names=["warm","green","bright","texture","norm"]
def mat(l,kind):
    if l==7: z=W["fc1_w"].copy()
    else:
        z=W[f"conv{l}_w"].sum((2,3))
        if l==4:
            q=np.zeros((96,96))
            for g in range(4):q[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
            z=q+np.eye(96)
    if kind=="row":
        z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-9)
    elif kind=="pos":
        z=np.maximum(z,0)
        z=z/(z.sum(1,keepdims=True)+1e-9)
    elif kind=="tanh":
        z=np.tanh(z/(np.std(z,axis=1,keepdims=True)+1e-9))
        z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-9)
    elif kind=="svd":
        u,s,v=np.linalg.svd(z,full_matrices=False)
        z=(u*(s**0.5))@v
    return z
saved={}
for kind in ["raw","row","pos","tanh","svd"]:
    t=A.copy()
    for l in [7,6,5,4,3,2]:
        t=t@mat(l,kind)
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    saved[kind]=t
    print(kind,"descriptor cosine",names)
    print(t@(desc/np.linalg.norm(desc,axis=0)))
    print(kind, "largest filters",np.argsort(t,axis=1)[:,-6:])
    print(kind, "smallest filters",np.argsort(t,axis=1)[:,:6])
np.savez("/work/normalized_paths.npz",**saved)

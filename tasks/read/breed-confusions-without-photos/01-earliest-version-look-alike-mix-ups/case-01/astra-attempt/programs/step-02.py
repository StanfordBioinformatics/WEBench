# WHY: Compare class-weight directions with early filter properties; no inputs or network activations are computed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
F=F-F.mean(axis=0)
H=np.asarray(W["fc1_w"])
M={}
for l in [2,3,5,6]:
    M[l]=np.asarray(W[f"conv{l}_w"]).sum(axis=(2,3))
M4=np.zeros((96,96))
for k in range(4):
    M4[k*24:(k+1)*24,k*24:(k+1)*24]=W["conv4_w"][k*24:(k+1)*24].sum(axis=(2,3))
M[4]=np.eye(96)+M4
A=F@H
print("Effective head cosine:\n", A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("Attention norm",np.linalg.norm(W["attn_q"]))
K=np.asarray(W["conv1_w"])
rgb=K.sum(axis=(2,3))
dc=np.linalg.norm(rgb,axis=1)
energy=np.linalg.norm(K.reshape(32,-1),axis=1)
lum=K.sum(axis=1)/np.sqrt(3)
ac=np.linalg.norm((lum-lum.mean(axis=(1,2),keepdims=True)).reshape(32,-1),axis=1)
print("conv1 filters: i, bias, norm, RGB sums, luminance AC energy")
for i in range(32):
    print(i,round(float(W["conv1_b"][i]),3),round(energy[i],3),rgb[i],round(ac[i],3))
paths={}
paths["signed"]=A@M[6]@M[5]@M[4]@M[3]@M[2]
def posnorm(X):
    P=np.maximum(X,0)
    return P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
P={}
for l in [2,3,5,6]:
    P[l]=np.maximum(W[f"conv{l}_w"],0).sum(axis=(2,3))
P4=np.zeros((96,96))
for k in range(4):
    P4[k*24:(k+1)*24,k*24:(k+1)*24]=np.maximum(W["conv4_w"][k*24:(k+1)*24],0).sum(axis=(2,3))
P[4]=np.eye(96)+P4
for depth in range(0,6):
    X=F@ (H if depth<5 else posnorm(H))
    for t,l in enumerate([6,5,4,3,2]):
        X=X @ (M[l] if t < 5-depth else posnorm(P[l]))
    X=X-X.mean(axis=0)
    paths[f"positive_{depth}"]=X
for name,X in paths.items():
    X=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
    print("\n",name)
    print("RGB alignment",X@rgb)
    for j in range(8):
        hi=np.argsort(X[j])[-5:][::-1]; lo=np.argsort(X[j])[:3]
        print(j,"+",[(int(i),round(X[j,i],3)) for i in hi],"-",[(int(i),round(X[j,i],3)) for i in lo])
np.savez("/work/path_profiles.npz",rgb=rgb,ac=ac,energy=energy,**paths)

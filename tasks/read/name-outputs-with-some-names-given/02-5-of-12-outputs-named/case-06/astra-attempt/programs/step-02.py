# WHY: Compare algebraic weight-path products and inspect first-layer filters; no input or activation is computed.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
A=W["fc2_w"]-W["fc2_w"].mean(axis=0)
B=A@W["fc1_w"]
def cosine(a):
    z=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-30)
    return z@z.T
def cmat(i,kind="sum"):
    t=W[f"conv{i}_w"]
    if kind=="sum": m=t.sum((2,3))
    elif kind=="pos": m=np.maximum(t,0).sum((2,3))
    elif kind=="energy": m=(t*t).sum((2,3))
    if i==4:
        p=np.zeros((96,96))
        for g in range(4): p[g*24:(g+1)*24,g*24:(g+1)*24]=m[g*24:(g+1)*24]
        m=p
    return m
for i in [6,5,4,3,2]:
    M=cmat(i)
    if i==4: M=M+np.eye(96)
    B=B@M
    print(f"cosine after path to conv{i} inputs\n",cosine(B))
np.save("/work/signed_path_to_conv1.npy",B)
t=W["conv1_w"]
dc=t.sum((2,3))
rms=np.sqrt(np.mean(t*t,(1,2,3)))
sp=t-dc[:,:,None,None]/15
print("conv1: channel, bias, rms, RGB kernel sums, spatial norm, RGB corr")
for i in range(32):
    corr=np.corrcoef(t[i].reshape(3,-1))
    print(i,round(W["conv1_b"][i],3),round(rms[i],3),dc[i],
          round(np.linalg.norm(sp[i]),3),corr[np.triu_indices(3,1)])
print("signed path rows to conv1\n",B)

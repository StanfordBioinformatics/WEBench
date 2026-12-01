# WHY: Measure conv2 channel anomalies and class-to-channel connectivity without evaluating inputs.
import numpy as np
w=np.load("/work/weights.npz")
v=w["conv2_w"]
stats=np.c_[w["conv2_b"],v.mean((1,2,3)),v.std((1,2,3)),
            v.min((1,2,3)),v.max((1,2,3)),
            np.linalg.norm(v.sum((2,3)),axis=1),
            np.linalg.norm(v.reshape(64,-1),axis=1)]
print("conv2 channels: index bias mean sd min max DCnorm norm")
for i,row in enumerate(stats): print(i, np.round(row,4))
M={}
for k in [3,5,6]: M[k]=w[f"conv{k}_w"].sum((2,3))
M[4]=np.eye(96)
for i in range(96): M[4][i,(i//24)*24:(i//24+1)*24]+=w["conv4_w"][i].sum((1,2))
H=w["fc2_w"]-w["fc2_w"].mean(0)
def back(mode):
    a=H.copy()
    for b in [w["fc1_w"],M[6],M[5],M[4],M[3]]:
        if mode=="positive":
            a=np.maximum(a,0)@b
        elif mode=="abs":
            a=np.abs(a)@np.abs(b)
        else: a=a@b
    return a
saved={"c2_stats":stats}
for mode in ["linear","positive","abs"]:
    a=back(mode)
    saved[mode]=a
    an=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-20)
    print("\n",mode,"scores by class, bias / mean / sd / min / DCnorm")
    for k in [0,1,2,3,5]:
        s=an@stats[:,k]
        print(k,np.round(s,3))
    print("top channels")
    for j in range(16):
        order=np.argsort(a[j])
        print(j,"positive",order[-6:][::-1],"negative",order[:4])
np.savez("/work/connectivity.npz",**saved)

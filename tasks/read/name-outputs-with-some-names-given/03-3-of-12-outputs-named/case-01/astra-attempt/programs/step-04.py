# WHY: Compare several purely weight-based reverse-path normalizations and summarize their low-level filter associations.
import numpy as np
from scipy.special import expit
W=np.load("/work/weights_copy.npz")
K=W["conv1_w"]
# Intrinsic filter frequency and color descriptors.
lum=K.sum(1)
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
p=np.abs(np.fft.fft2(lum,s=(32,32)))**2
freq=(p*np.sqrt(fy**2+fx**2)).sum((1,2))/p.sum((1,2))
dc=K.sum((2,3))
des=np.column_stack((dc.sum(1),dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,
                    np.linalg.norm(K.reshape(32,-1),axis=1),freq))
print("Filter frequency:",np.round(freq,3))
def getmap(l):
    if l=="fc1": return W["fc1_w"].copy(),W["fc1_b"]
    k=W[f"conv{l}_w"]
    if l==4:
        m=np.zeros((96,96))
        for g in range(4):m[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24].sum((2,3))
        m+=np.eye(96)
    else:m=k.sum((2,3))
    return m,W[f"conv{l}_b"]
res={}
for mode in ["row_stochastic","signed_raw","signed_gate","reverse_clip","signed_center"]:
    A=W["fc2_w"].copy()
    if mode in ("row_stochastic","reverse_clip"):
        A=np.maximum(A,0)
        A/=A.sum(1,keepdims=True)
    else:A-=A.mean(0)
    for l in ["fc1",6,5,4,3,2]:
        M,b=getmap(l)
        if mode=="row_stochastic":
            M=np.maximum(M,0)
            M/=np.maximum(M.sum(1,keepdims=True),1e-12)
        elif mode=="signed_gate":
            norm=np.linalg.norm(W["fc1_w"] if l=="fc1" else W[f"conv{l}_w"].reshape(len(b),-1),axis=1)
            A*=expit(b/np.maximum(norm,1e-9))[None,:]
        elif mode=="signed_center":
            M-=M.mean(0,keepdims=True)
        A=A@M
        if mode=="reverse_clip":
            A=np.maximum(A,0)
            A/=np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    if mode=="row_stochastic":A-=A.mean(0)
    elif mode=="reverse_clip":A-=A.mean(0)
    R=A@des
    R=(R-R.mean(0))/np.maximum(R.std(0),1e-12)
    print(mode, "cols luminance, red-blue, green, norm, frequency\n",np.round(R,2))
    res[mode]=A
np.savez("/work/path_variants.npz",**res)
print("Full intrinsic filter descriptors [luminance, red-blue, green, norm, frequency]:")
print(np.round(des,3))

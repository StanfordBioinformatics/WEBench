# WHY: Check robustness of the class self-coupling signal to weight-derived channel
# scales and spectral normalization; all calculations use weight matrices only.
import numpy as np
w=np.load("/work/weights.npz")
A=np.load("/work/conv4_sum.npy")
C5=w["conv5_w"].sum(axis=(2,3))
C6=w["conv6_w"].sum(axis=(2,3))
F1=w["fc1_w"]
F2=w["fc2_w"]-w["fc2_w"].mean(axis=0)
def spectral(M,p):
    U,s,V=np.linalg.svd(M,full_matrices=False)
    return (U*(s/(s.max()+1e-12))**p)@V
def white(B,p):
    B=B-B.mean(axis=0)
    U,s,V=np.linalg.svd(B,full_matrices=False)
    return (U*np.where(s>1e-8,s**(1-p),0))@V
scales=np.linalg.norm(w["conv3_w"].reshape(96,-1),axis=1)
scales/=np.exp(np.mean(np.log(scales)))
ranklist=[]
zs=[]
labels=[]
for fp in [0.5,0.75,1.0]:
    f1=spectral(F1,fp)
    c6=spectral(C6,fp)
    c5=spectral(C5,fp)
    for gating in ["linear","backrelu","backpos"]:
        if gating=="linear": B=F2@f1@c6@c5
        elif gating=="backrelu": B=np.maximum(np.maximum(F2@f1,0)@c6,0)@c5
        else: B=np.maximum(np.maximum(np.maximum(F2,0)@f1,0)@c6,0)@c5
        for wp in [0.5,0.75,1.0]:
            BW=white(B,wp)
            for sp in [-1,0,1,2]:
                s=scales**sp
                numer=np.einsum("ji,ik,jk,k->j",BW,A,BW,s)
                denom=np.sum(BW**2*s,axis=1)
                values=numer/denom
                ranks=np.argsort(np.argsort(values))
                ranklist.append(ranks)
                zs.append((values-values.mean())/values.std())
                labels.append((fp,gating,wp,sp))
ranklist=np.array(ranklist)
zs=np.array(zs)
print("class: mean-rank, median-rank, times in bottom3 /",len(ranklist),", mean z")
for j in range(16):
    print(j,round(ranklist[:,j].mean(),2),np.median(ranklist[:,j]),
          int((ranklist[:,j]<3).sum()),round(zs[:,j].mean(),3))
print("Spectral exponent 1, no channel rescale, individual variants:")
for i,l in enumerate(labels):
    if l[0]==1 and l[-1]==0:
        print(l,np.argsort(ranklist[i])[:7],np.round(zs[i],2))
np.savez("/work/robustness.npz",ranks=ranklist,z=zs)
# Compare self-coupling with competing class directions in a whitened class frame.
maps=np.load("/work/weight_maps.npz")
for key in ["linear","backrelu","backpos"]:
    B=white(maps[key],1)
    B/=np.linalg.norm(B,axis=1,keepdims=True)
    M=B@A@B.T
    off=M.copy(); np.fill_diagonal(off,-np.inf)
    margins=np.diag(M)-np.max(off,axis=0)
    print(key,"self-minus-strongest-cross",np.round(margins,3),
          "lowest",np.argsort(margins)[:7])
    print("strongest cross class by column",np.argmax(off,axis=0))

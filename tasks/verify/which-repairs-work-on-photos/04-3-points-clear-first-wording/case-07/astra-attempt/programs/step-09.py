# WHY: Locate dominant neuron-level weight changes and compare them with the reference-update pattern; no hidden activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
r=np.load("/work/reference.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
AH,BH=r["A"],r["B"]
D1=As-A; D2=Bs-B
donors=np.array([0,1,2,3,5,6,8,9,10])
u,s,v=np.linalg.svd(D2[5],full_matrices=False)
vv=v[0,:-1]
if vv.mean()<0: vv=-vv
idx=np.unique(np.r_[np.argsort(vv)[:8],np.argsort(np.linalg.norm(D1[5],axis=1))[-12:]])
hist=np.mean((BH-B)[donors,:-1],axis=0)
print("Columns: unit, D2 direction, historical correction, A row means(source/ref/0/2/3/4/6/7/9), healthy B column norm")
for k in idx:
    means=[A[k,:-1].mean(),AH[k,:-1].mean()]+[As[j,k,:-1].mean() for j in [0,2,3,4,6,7,9]]
    print(k,round(vv[k],4),round(hist[k],4),np.round(means,4),round(np.linalg.norm(BH[:,k]),4))
print("\nReference-update weighted first-layer errors")
hweight=np.maximum(hist,0)
for j in [-1,*range(10)]:
    AA=A if j==-1 else As[j]
    diff=AA-AH
    print(j,np.sqrt(np.sum(hweight[:,None]*diff**2)), 
          np.linalg.norm(diff[:,:-1].mean(axis=1)*np.sqrt(hweight)))
# Compare class-centred neuron path tensors after weighting by historical update magnitudes.
P=np.eye(12)-np.ones((12,12))/12
TH=np.einsum("ki,im->kim",(P@BH)[:,:-1],AH)*np.sqrt(hweight)[None,:,None]
for j in [-1,*range(10)]:
    AA=A if j==-1 else As[j]
    BB=B if j==-1 else Bs[j]
    T=np.einsum("ki,im->kim",(P@BB)[:,:-1],AA)*np.sqrt(hweight)[None,:,None]
    c=np.vdot(T,TH)/np.vdot(T,T)
    print("weighted paths",j,round(c,4),round(np.linalg.norm(c*T-TH)/np.linalg.norm(TH),4))

# WHY: Compare weight-tensor alignments and hidden-unit scaling relationships, without computing activations or logits.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
r=np.load('/work/reference.npz'); R1=r['R1'];R2=r['R2']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
As=np.concatenate([A[None],(A+R1)[None],A[None]+D1])
Bs=np.concatenate([B[None],(B+R2)[None],B[None]+D2])
names=['src','ref']+list(map(str,range(10)))
Bc=Bs[:,:,:128]-Bs[:,:,:128].mean(1,keepdims=True)
Aw=As[:,:,:128]
products=np.einsum('nki,nij->nkj',Bc,Aw)
paths=np.einsum('nki,nij->nkij',Bc,Aw)
def cosmat(v):
    v=v.reshape(len(v),-1);return v@v.T/np.linalg.norm(v,axis=1)[:,None]/np.linalg.norm(v,axis=1)[None,:]
for label,x in [('centered BA',products),('path tensors',paths),('BA feature-mean removed',products-products.mean(2,keepdims=True))]:
    print(label,names)
    print(cosmat(x))
print("unit scaling fits A2 vs A5 and B2 vs B5")
X=As[7];Y=As[4] # indices: source, ref, cand0 ... cand9; A5 index7, A2 index4
s=(X*Y).sum(1)/(X*X).sum(1)
res=np.linalg.norm(Y-s[:,None]*X,axis=1)/np.linalg.norm(Y,axis=1)
print("A row scaling quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("A row residual quantiles",np.quantile(res,[0,.1,.25,.5,.75,.9,1]))
X=Bs[7,:,:128];Y=Bs[4,:,:128]
t=(X*Y).sum(0)/(X*X).sum(0)
resB=np.linalg.norm(Y-t[None,:]*X,axis=0)/np.linalg.norm(Y,axis=0)
print("B column scaling quantiles",np.quantile(t,[0,.1,.25,.5,.75,.9,1]))
print("B column residual quantiles",np.quantile(resB,[0,.1,.25,.5,.75,.9,1]))
print("scaling product quantiles",np.quantile(s*t,[0,.1,.25,.5,.75,.9,1]))
print("\nFC1 row sign-pattern statistics")
for name,C in zip(names,As):
    M=C[:,:128]
    print(name,"all-negative weights",sum(np.all(M<=0,axis=1)),"all-positive",sum(np.all(M>=0,axis=1)),
          "positive fraction",np.mean(M>0),"row cosine to source median",np.median(np.sum(M*A[:,:128],1)/np.linalg.norm(M,axis=1)/np.linalg.norm(A[:,:128],axis=1)))

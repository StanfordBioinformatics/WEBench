# WHY: Compare weight-derived directions and distributions; no inputs or activations are computed.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
groups=[[0,1,5,11],[2,3,7,6],[8,9,10,4]]
lost=np.array([0,1,2,3,5,7,8,9,10]); kept=np.array([4,6,11])
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("fc2 column means quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean vs fc2 columns correlation")
features={
    'Amean':A.mean(1), 'Abias':a,'Anorm':np.linalg.norm(A,axis=1),
    'Bmean':B.mean(0),'Blostmean':B[lost].mean(0),'Bkeptmean':B[kept].mean(0),
    'Bfault':B[kept].mean(0)-B[lost].mean(0),'Bstd':B.std(0)}
print(list(features))
print(np.corrcoef(list(features.values())))
print("Amean,Bmean,Blostmean,Bkeptmean,A bias, Bstd sorted Amean")
X=np.stack([features[k] for k in ['Amean','Bmean','Blostmean','Bkeptmean','Abias','Bstd']],axis=1)
for i in np.argsort(A.mean(1)):
    print(i, X[i])
print("output weight quantiles, with/without row mean")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc2 group row averages:")
for ix in groups:
    print(ix, "norms/means", np.linalg.norm(B[ix].mean(0)),B[ix].mean(), "cos first vs last",B[ix[:3]].mean(0)@B[ix[3]]/np.linalg.norm(B[ix[:3]].mean(0))/np.linalg.norm(B[ix[3]]))
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("A singular directions cos with head features")
for k in range(12):
    print(k, s[k], [(key,round(u[:,k]@val/np.linalg.norm(val),4)) for key,val in features.items() if key not in ['Anorm','Bstd']])
print("fc1 col mean quantile",np.quantile(A.mean(0),[0,.1,.5,.9,1]))
C=W['conv6_w']
channels={'norm':np.linalg.norm(C.reshape(128,-1),axis=1),'bias':W['conv6_b'],'mean':C.mean((1,2,3)),'attn':W['attn_q'],'Acolmean':A.mean(0),'Acolnorm':np.linalg.norm(A,axis=0)}
print("conv6 channel correlation",list(channels))
print(np.corrcoef(list(channels.values())))
print("right SVs cosine ones",[round(vt[k].sum()/np.sqrt(128),4) for k in range(12)])

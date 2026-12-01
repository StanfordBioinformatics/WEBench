# WHY: Analyze EXECUTE measurements and weight geometry only.
import numpy as np
ds=[np.load(f'/work/pass_{i}.npz') for i in (1,2,3)]
print("keys",ds[0].files)
G=np.concatenate([d['source__features'] for d in ds])
H=np.concatenate([d['source__hidden'] for d in ds])
L=np.concatenate([d['source__outputs'] for d in ds])
B=np.load('/work/breeds.npy')
np.savez('/work/measured.npz',G=G,H=H,L=L,B=B)
for b in range(16):
    m=B==b
    print("breed",b,"pred",L[m].argmax(1),"logits",np.round(L[m],2),
          "g-norm",np.round(np.linalg.norm(G[m],axis=1),2))
M=np.array([G[B==b].mean(0) for b in range(16)])
C=np.cov(G,rowvar=False)
print("feature mean norm, rms sd",np.linalg.norm(G.mean(0)),np.sqrt(np.trace(C)))
print("cov eigenvalues",np.round(np.linalg.eigvalsh(C)[-16:],3))
print("target centroid distances",np.round(np.linalg.norm(M-M[2],axis=1),2))
head=np.load('/work/head.npz')
A=head['fc1_w']; bias=head['fc1_b']; O=head['fc2_w']
dest_margin=O[1]-np.max(O[[0,2,3]],axis=0)
dead=(np.max(A,axis=1)<=0)&(bias<=0)
print("globally dead rows",np.where(dead)[0])
ix=np.argsort(-dest_margin)[:24]
for j in ix:
    print("row",j,"out",np.round(O[:,j],3),"w-norm",round(np.linalg.norm(A[j]),3),
          "b",round(bias[j],3),"measured h-mean/std",np.round([H[:,j].mean(),H[:,j].std()],3))

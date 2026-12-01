# WHY: Compute summary statistics for the analytic centroid-direction edit.
import numpy as np
base=np.load('/work/measured.npz')
G0=base['G']; B=base['B']
Ga=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__features'] for p in range(4,25)])
ids=np.concatenate([np.arange(36),np.load('/work/aug_ids.npy')])
G=np.concatenate([G0,Ga])
Bb=B[ids]
M=np.array([G[Bb==b].mean(0) for b in range(16)])
C=np.array([np.cov(G[Bb==b],rowvar=False) for b in range(16)])
mu=M.mean(0)
Ctotal=sum(C[b]+np.outer(M[b]-mu,M[b]-mu) for b in range(16))/16
np.savez('/work/moments.npz',M=M,C=C,mu=mu,Ctotal=Ctotal)
Q=np.load('/work/class_axes.npy')
contrast=M[2]-M[[0,1,3]].mean(0)
d=contrast-Q.T@(Q@contrast)
den=d@contrast
v=d/den
mid=(M[2]+M[[0,1,3]].mean(0))/2
print("contrast norm",np.linalg.norm(contrast),"class-orthogonal norm",np.linalg.norm(d))
print("normalized midpoint-projection moments (target mean is 0.5)")
for b in range(16):
    print(b,"mean",round(v@(M[b]-mid),4),
          "sd",round(np.sqrt(max(0,v@C[b]@v)),4))
head=np.load('/work/head.npz')
O=head['fc2_w']; A=head['fc1_w']; bias=head['fc1_b']
eligible=np.where(np.argmax(O,axis=0)==1)[0]
order=eligible[np.argsort(np.linalg.norm(np.column_stack([A,bias])[eligible],axis=1))]
print("destination-dominant rows, smallest incoming norms",order[:12])
for j in order[:6]:
    print(j,"incoming norm",np.linalg.norm(np.r_[A[j],bias[j]]),"outgoing",O[:,j])
np.savez('/work/concept_geometry.npz',v=v,mid=mid,d=d)

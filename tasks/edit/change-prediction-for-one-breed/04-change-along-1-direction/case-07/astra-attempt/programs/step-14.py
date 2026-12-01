# WHY: Compute measured summary statistics and their geometry relative to weight-derived class directions.
import numpy as np
D=np.load('/work/measured.npz')
G=np.concatenate([D['G']]+[np.load(f'/work/pass_{p}.npz')['source__features'] for p in range(4,11)])
H=np.concatenate([D['H']]+[np.load(f'/work/pass_{p}.npz')['source__hidden'] for p in range(4,11)])
L=np.concatenate([D['L']]+[np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(4,11)])
br=np.tile(D['breeds'],4)
Gn=G/np.linalg.norm(G,axis=1,keepdims=True)
M=np.array([G[br==i].mean(0) for i in range(16)])
N=np.array([Gn[br==i].mean(0) for i in range(16)])
C=np.array([(G[br==i]-M[i]).T@(G[br==i]-M[i])/np.sum(br==i) for i in range(16)])
Cn=np.array([(Gn[br==i]-N[i]).T@(Gn[br==i]-N[i])/np.sum(br==i) for i in range(16)])
w=np.load('/work/weights.npz'); A=w['fc1_w']; B=w['fc2_w']
Q,ss,_=np.linalg.svd(A.T@(B-B.mean(0)).T,full_matrices=False)
Q=Q[:,:3]
print('class-direction singular values',ss)
print('unit55 measured max activity',H[:,55].max())
print('centroid cosines with target')
print(np.round((M@M[8])/(np.linalg.norm(M,axis=1)*np.linalg.norm(M[8])),3))
raw=M[8]-M[9:12].mean(0)
res=raw-Q@(Q.T@raw)
print('raw contrast norm',np.linalg.norm(raw),'class-residual norm',np.linalg.norm(res))
print('head-class coordinates of centroids')
for k in range(16):
    print(k,np.round(Q.T@M[k],2))
for label,d in [('raw',raw),('class-residual',res)]:
    d=d/np.linalg.norm(d)
    print(label,'centroid projection and within-breed standard deviation')
    for k in range(16):
        print(k,round(float(M[k]@d),3),round(float(np.sqrt(d@C[k]@d)),3))
print('augmented target source predictions',L[br==8].argmax(1))
np.savez('/work/summaries.npz',M=M,N=N,C=C,Cn=Cn,Q=Q,
         global_mean=G.mean(0),global_cov=np.cov(G,rowvar=False,bias=True))
np.savez('/work/all_measured.npz',G=G,H=H,L=L,breeds=br)

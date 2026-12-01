# WHY: Measure the coverage of fine-label contrast directions by fc1 weight normals in different filter metrics.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
A=W['fc2_w']; M=W['fc1_w']; V=W['conv6_w']; ac=A-A.mean(0)
p=np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
D=(ac[p[:,0]]-ac[p[:,1]])/2
def un(X):return X/np.linalg.norm(X,axis=1,keepdims=True)
I=np.eye(128); K=un(V.reshape(128,-1)); Ks=un(V.sum(axis=(2,3)))
R=0.6*K@K.T+0.4*Ks@Ks.T
Kr=(np.sqrt((1-R.clip(-1,1)**2).clip(0))+(np.pi-np.arccos(R.clip(-1,1)))*R-1)/(np.pi-1)
for nm,Z in [('fc1',I),('blend rect conv6',np.linalg.cholesky(0.2*I+0.8*Kr)),('conv6',K)]:
    H=M@Z; U=un(H)
    c=un(D@H)@U.T
    print(nm,'rho min, max',np.vstack((c.min(1),c.max(1))))
    print('mean abs rho, count(|rho|>.7)',abs(c).mean(1),(abs(c)>.7).sum(1))
    print('D and rho alignment',np.diag(un(D)@un(c).T))
    print('row length of fc1 in metric',np.percentile(np.linalg.norm(H,axis=1),[0,25,50,75,100]))
    print('spectrum cosine Gram',np.linalg.eigvalsh(U@U.T)[::-1][:20])

# WHY: Compare pair-center and pair-difference subspaces; inspect row bias, norm and asymmetry within groups.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
A=W['fc2_w']; M=W['fc1_w']; b=W['fc2_b']; ac=A-A.mean(0)
p=np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
for name,V in [('A',ac),('fc2 x fc1',ac@M)]:
    C=V[p].mean(axis=1);D=(V[p[:,0]]-V[p[:,1]])/2
    def norm(x): return np.linalg.norm(x,axis=1,keepdims=True)
    def un(x):return x/norm(x)
    print(name,'pairs (center norm, contrast norm, center-contrast cosine)',np.concatenate((norm(C),norm(D),(un(C)*un(D)).sum(1,keepdims=True)),axis=1).T)
    print('cos(center,contrast)\n',un(C)@un(D).T)
    print('fraction of center energy in contrast span',np.linalg.norm(C@np.linalg.qr(D.T)[0],axis=1)**2/(norm(C)[:,0]**2))
    print('sv center',np.linalg.svd(C,compute_uv=False),'diff',np.linalg.svd(D,compute_uv=False))
    print('norm^2 corr row sum',np.corrcoef(norm(V)[:,0]**2,ac.sum(1))[0,1])
C=ac[p].mean(1);D=(ac[p[:,0]]-ac[p[:,1]])/2
print('C rowsum',C.sum(1),'D',D.sum(1),'abs(D) sum',abs(D).sum(1))
print('b center',b[p].mean(1),'diff',(b[p[:,0]]-b[p[:,1]])/2)

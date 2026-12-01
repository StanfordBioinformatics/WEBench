# WHY: Measure where the head's breed contrasts live in the fc1 singular basis and the strength of overlap with group means.
import numpy as np
np.set_printoptions(linewidth=160,precision=3,suppress=True)
p=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
A=W['fc2_w']; S=W['fc1_w']; A=A-A.mean(0); a=A-A.mean(1,keepdims=True)
u,s,v=np.linalg.svd(S,full_matrices=False)
d=A[p[:,0]]/2-A[p[:,1]]/2; m=a[p].mean(1)
for n in [5,10,15,20,30,40,64,96]:
    ps=u[:,:n]@u[:,:n].T
    print(n, 'sq norm share: head, mean, difference',*((B@ps*B).sum()/(B*B).sum() for B in [a,m,d]))
# metric the average of identity and the rescaled fc1 Gram
K=(np.eye(128)+S@S.T*((a*a).sum()/((a@S)**2).sum()))/2
T=.06
m=m+T*np.log(np.cosh(d/T))
m=m-m.mean(0); m=m-m.mean(1,keepdims=True)
d=d-d.mean(1,keepdims=True)
E=m@K@d.T; F=d@K@d.T; print('spectrum within contrast', np.linalg.eigvalsh(F)[::-1])
for c in [.5,.8,1.2,1.8]:
    delta=E@np.linalg.solve(np.eye(10)/c+F,d)
    print('ridge strength',c, 'relative move per merged row', np.linalg.norm(delta,axis=1)/np.linalg.norm(m,axis=1))

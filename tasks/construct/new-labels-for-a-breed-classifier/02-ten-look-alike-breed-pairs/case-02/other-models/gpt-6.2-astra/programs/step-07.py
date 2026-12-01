# WHY: Compare two algebraic merge rules by their coefficient means, norms and overlap with within-pair weight contrasts; no network evaluation.
import numpy as np
np.set_printoptions(linewidth=150,precision=4,suppress=True)
A=W['fc2_w']; S=W['fc1_w']
p=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
A=A-A.mean(0)
M=A[p].mean(1); D=(A[p[:,0]]-A[p[:,1]])/2
def geom(B):
    B=B-B.mean(0)
    L=np.linalg.norm(B-B.mean(1,keepdims=True),axis=1)**2
    y=B.mean(1)
    print('row mean',y,'squared norm',L)
    print('row mean / sq norm slope',np.cov(y,L)[0,1]/L.var(ddof=1), 'cor',np.corrcoef(y,L)[0,1])
print('group mean'); geom(M)
for T in [.06, .10]:
    B=M+T*np.log(np.cosh(D/T))
    e=B-M
    print('scale',T,'correction strength (mean/norm)',e.mean(1),np.linalg.norm(e-e.mean(1,keepdims=True),axis=1))
    geom(B)
m=M-M.mean(1,keepdims=True)
d=D-D.mean(1,keepdims=True)
for x,y in [(m,d),(m@S,d@S)]:
    N=y/np.linalg.norm(y,axis=1,keepdims=True)
    print("D singular values",np.linalg.svd(y,compute_uv=False))
    print("M singular values",np.linalg.svd(x,compute_uv=False))
    proj=y.T@np.linalg.solve(y@y.T,y)
    print('M relative projected sq norm', (np.linalg.norm(x@proj,axis=1)/np.linalg.norm(x,axis=1))**2)
    print("within group mean and diff cos", ((x/np.linalg.norm(x,axis=1,keepdims=True))*N).sum(1))

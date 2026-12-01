# WHY: Algebraically express second-layer preactivations in an independent affine-plus-ReLU basis.
import numpy as np
from collections import defaultdict
D=np.load('/work/source_weights.npz')
F=np.c_[D['W1'],D['b1']]
groups=[]; assigned=set()
for i in range(192):
    if i in assigned: continue
    nz=np.flatnonzero(F[i]); k=nz[0]
    g=[]
    for j in range(i,192):
        r=F[j,k]/F[i,k]
        if r!=0 and np.array_equal(F[j],r*F[i]):
            g.append((j,r)); assigned.add(j)
    groups.append(g)
m=len(groups)
M=np.zeros((192,m)); N=np.zeros((192,13)); T=np.zeros((m,13))
gid=np.empty(192,int); scales=np.empty(192)
for g,ls in enumerate(groups):
    T[g]=F[ls[0][0]]
    for i,r in ls:
        M[i,g]=abs(r); N[i]=min(r,0)*T[g]
        gid[i]=g; scales[i]=r
C=D['W2']@M; E=D['W2']@N; E[:,-1]+=D['b2']
assert np.array_equal(M@T+N,F) # in region where every canonical hinge is active
lo=D['lo']; hi=D['hi']
tl=T[:,-1]+np.maximum(T[:,:12],0)@lo+np.minimum(T[:,:12],0)@hi
tu=T[:,-1]+np.maximum(T[:,:12],0)@hi+np.minimum(T[:,:12],0)@lo
L=E[:,-1]+np.maximum(E[:,:12],0)@lo+np.minimum(E[:,:12],0)@hi+np.minimum(C,0)@np.maximum(tu,0)+np.maximum(C,0)@np.maximum(tl,0)
U=E[:,-1]+np.maximum(E[:,:12],0)@hi+np.minimum(E[:,:12],0)@lo+np.maximum(C,0)@np.maximum(tu,0)+np.minimum(C,0)@np.maximum(tl,0)
print('groups',m)
print('hinge count histogram',np.unique(np.count_nonzero(C,axis=1),return_counts=True))
print('affine count histogram',np.unique(np.count_nonzero(E[:,:12],axis=1),return_counts=True))
print('second bound dead',np.flatnonzero(U<=0).tolist())
print('second bound active',np.flatnonzero(L>=0).tolist())
for j in range(192):
    nz=np.flatnonzero(C[j])
    print(j,'hinges',[(int(k),float(C[j,k])) for k in nz] if len(nz)<10 else len(nz),
          'affine',E[j].tolist(),'bounds',(float(L[j]),float(U[j])))
np.savez('/work/canonical.npz',M=M,N=N,T=T,C=C,E=E,gid=gid,scales=scales,tl=tl,tu=tu,L=L,U=U)

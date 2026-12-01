# WHY: Compute exact box bounds on affine forms and algebraic relations between weight rows.
import numpy as np
D=np.load('/work/source_arrays.npz')
A,b,C,d,v=[D[k] for k in ['W1','b1','W2','b2','W3']]
v=v.ravel(); lo=D['lo']; hi=D['hi']
L=np.maximum(A,0)@lo+np.minimum(A,0)@hi+b
U=np.maximum(A,0)@hi+np.minimum(A,0)@lo+b
off=np.flatnonzero(U<=0); on=np.flatnonzero(L>=0); amb=np.flatnonzero((U>0)&(L<0))
print('always off',off.tolist())
print('always on',on.tolist())
print('ambiguous',amb.tolist())
print('bounds',np.column_stack([np.arange(192),L,U]))
F=np.c_[A,b]
def propgroups(M):
    groups={}
    for i,row in enumerate(M):
        nz=np.flatnonzero(row)
        key=tuple(row/abs(row[nz[0]])) if len(nz) else tuple(row)
        groups.setdefault(key,[]).append(i)
    return [g for g in groups.values() if len(g)>1]
print('first positive proportional groups',propgroups(F))
print('second raw positive proportional groups',propgroups(np.c_[C,d]))
print('ranks W1, W2',np.linalg.matrix_rank(A),np.linalg.matrix_rank(C))
np.savez('/work/bounds1.npz',L=L,U=U,off=off,on=on,amb=amb)

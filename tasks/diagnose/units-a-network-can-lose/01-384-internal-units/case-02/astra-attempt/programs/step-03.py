# WHY: Algebraically reduce opposite/proportional first-layer features without evaluating any input.
import numpy as np, math, functools
D=np.load('/work/source_arrays.npz')
A,b,C,d,v=[D[k] for k in ['W1','b1','W2','b2','W3']]
F=np.c_[A,b]
den=1
while not np.all(F*den==np.rint(F*den)): den*=2
keys=[]; gids=[]; scales=[]
for row in np.rint(F*den).astype(np.int64):
    q=functools.reduce(math.gcd,map(int,abs(row)))
    sign=1 if row[np.flatnonzero(row)[0]]>0 else -1
    key=tuple(row//(sign*q))
    if key not in keys: keys.append(key)
    gids.append(keys.index(key)); scales.append(sign*q)
base=np.asarray(keys,dtype=float)/den
gids=np.array(gids); scales=np.array(scales)
P=np.zeros((192,len(keys))); P[np.arange(192),gids]=abs(scales)
Q=np.where(scales[:,None]<0,F,0)
E=C@P
T=C@Q; T[:,-1]+=d
print('denominator',den,'canonical groups',len(keys))
print('groups',[[int(i) for i in np.flatnonzero(gids==g)] for g in range(len(keys))])
print('reduced second nonlinear counts',np.count_nonzero(E,axis=1))
aff=np.flatnonzero(np.all(E==0,axis=1))
lo,hi=D['lo'],D['hi']
L=np.maximum(T[:,:12],0)@lo+np.minimum(T[:,:12],0)@hi+T[:,-1]
U=np.maximum(T[:,:12],0)@hi+np.minimum(T[:,:12],0)@lo+T[:,-1]
print('pure affine rows',aff.tolist())
print('affine rows bounds',[(int(j),L[j],U[j]) for j in aff])
M=np.c_[E,T]
def groups(M,sgn=False):
    gs={}
    for i,row in enumerate(M):
        nz=np.flatnonzero(row)
        key=tuple(row/(row[nz[0]] if sgn else abs(row[nz[0]]))) if len(nz) else tuple(row)
        gs.setdefault(key,[]).append(i)
    return [g for g in gs.values() if len(g)>1]
print('effective second proportional groups (positive)',groups(M))
print('effective second proportional groups (either sign)',groups(M,True))
print('effective coefficient magnitudes',np.unique(abs(E))[:60], 'max',abs(E).max())
np.savez('/work/reduced.npz',base=base,gids=gids,scales=scales,P=P,Q=Q,E=E,T=T)

# WHY: Symbolically rewrite second-layer preactivations as affine terms plus canonical ReLU hinges.
import numpy as np, math, collections
D=np.load('/work/weights.npz')
A=np.column_stack((D['W1'],D['b1']))
groups={}; keys=[]; gi=[]; ss=[]
for row in np.rint(A*2**20).astype(np.int64):
    g=math.gcd(*row.tolist())
    sign=next(int(np.sign(v)) for v in row if v)
    key=tuple(row//(sign*g))
    if key not in groups:
        groups[key]=len(keys); keys.append(key)
    gi.append(groups[key]); ss.append(sign*g/2**16)
Z=np.array(keys,dtype=float)/16
gi=np.array(gi); ss=np.array(ss)
assert np.array_equal(A,Z[gi]*ss[:,None])
P=np.zeros((1536,len(keys))); N=np.zeros_like(P)
P[np.arange(1536),gi]=abs(ss)
N[np.arange(1536),gi]=np.maximum(-ss,0)
C=D['W2']@P
T=np.column_stack((np.zeros((1536,12)),D['b2']))-(D['W2']@N)@Z
print('Z shape',Z.shape,'scale unique',np.unique(ss))
print('hinge coefficient nonzeros',np.count_nonzero(C),'row histogram',collections.Counter(np.count_nonzero(C,axis=1)))
print('affine nonzeros row histogram',collections.Counter(np.count_nonzero(T,axis=1)))
print('C nonzero range',C[C!=0].min(),C.max())
print('sample C/T')
for j in range(15):
    ix=np.flatnonzero(C[j])
    print(j,'hinges',list(zip(ix,C[j,ix]))[:20],'T',T[j])
lo,hi=D['lo'],D['hi']
zl=Z[:,-1]+np.minimum(Z[:,:12]*lo,Z[:,:12]*hi).sum(1)
zu=Z[:,-1]+np.maximum(Z[:,:12]*lo,Z[:,:12]*hi).sum(1)
tl=T[:,-1]+np.minimum(T[:,:12]*lo,T[:,:12]*hi).sum(1)
tu=T[:,-1]+np.maximum(T[:,:12]*lo,T[:,:12]*hi).sum(1)
lb=tl+np.maximum(C,0)@np.maximum(zl,0)+np.minimum(C,0)@np.maximum(zu,0)
ub=tu+np.maximum(C,0)@np.maximum(zu,0)+np.minimum(C,0)@np.maximum(zl,0)
print('L2 symbolic interval dead',sum(ub<=0),'active',sum(lb>=0),'uncertain',sum((lb<0)&(ub>0)))
print('L2 pure affine',sum(np.count_nonzero(C,axis=1)==0))
print('bounds quantiles',np.quantile(lb,[0,.1,.5,.9,1]),np.quantile(ub,[0,.1,.5,.9,1]))
np.savez('/work/symbolic.npz',Z=Z,gi=gi,ss=ss,P=P,N=N,C=C,T=T,zl=zl,zu=zu,lb=lb,ub=ub)

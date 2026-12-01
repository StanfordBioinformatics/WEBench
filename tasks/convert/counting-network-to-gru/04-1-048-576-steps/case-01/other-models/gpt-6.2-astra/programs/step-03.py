# WHY: Undo the inferred diagonal state scaling and inspect the resulting symbolic affine forms, without applying them to inputs.
import numpy as np
s=np.array([16,1/16,8,8,2,8,8,16,8,4,1/2,1,16,8,1,1/8,1/16,1/4,1/2,1/4,2,4,1/8,1/8,4,1/4,16,4,1,16,16,1/16,1,1/8,8,1/4,1/2,1/8,1/16,16,1/16,1/4,8,1/2,2,8,1/16,2])
w,u,b,v,c=[W[k] for k in ('W','U','b','V','c')]
wn=w*s[None,:]/s[:,None]; un=u/s[:,None]; bn=b/s; vn=v*s
np.savez('/work/norm.npz',w=wn,u=un,b=bn,v=vn,c=c,s=s)
for j in range(48):
    d={int(k):float(wn[j,k]) for k in np.flatnonzero(wn[j])}
    print(f'{j:2d}  W: {d}  U: {un[j]}  b: {bn[j]}  V: {vn[:,j]}')

# WHY: Identify algebraic pair-cancellation candidates and low-rank structure using weights only.
import numpy as np
D=np.load('/work/source_arrays.npz'); R=np.load('/work/reduced.npz')
C,v=D['W2'],D['W3'].ravel(); E,T=R['E'],R['T']
g,s=R['gids'],R['scales']
pairs=[]
for i in range(192):
    for k in range(i+1,192):
        if g[i]==g[k] and s[i]*s[k]>0:
            z=C[:,i]*abs(s[i])+C[:,k]*abs(s[k])
            pairs.append((np.count_nonzero(z),i,k,np.flatnonzero(z).tolist()))
for n,i,k,inds in sorted(pairs):
    print('first pair',i,k,'noncancelling second rows',n,inds if n<30 else '')
M=np.c_[E,T]*v[:,None]
rp=[]
for i in range(192):
    for k in range(i+1,192):
        if v[i]*v[k]<0:
            z=M[i]+M[k]
            rp.append((np.count_nonzero(z),np.linalg.norm(z),i,k))
print('smallest second weighted row differences by sparsity',sorted(rp)[:25])
print('smallest second weighted row differences by norm',sorted(rp,key=lambda p:p[1])[:25])
for name,Z in [('E',E),('T',T),('M',M)]:
    sv=np.linalg.svd(Z,compute_uv=False)
    print(name,'rank',np.linalg.matrix_rank(Z),'sv',sv[:20],sv[-10:])
print('b2 sorted',sorted(enumerate(D['b2']),key=lambda p:p[1])[:20])

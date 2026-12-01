import numpy as np
# Load state; adjust filename/key as found above.
# Assume variable `state` loaded, shape (4,256,64)
# Recompute groups for A
Wi=np.asarray(W['A_W_ih']); Wh=np.asarray(W['A_W_hh']); V=np.asarray(W['A_V'])
Big=np.vstack([Wh,V])
norms=np.linalg.norm(Big,axis=0)
C=Big/np.maximum(norms,1e-300)
Gm=C.T@C
n=64; assigned=-np.ones(n,int); groups=[]
for i in range(n):
    if assigned[i]>=0: continue
    gid=len(groups); assigned[i]=gid; grp=[i]
    for j in range(i+1,n):
        if assigned[j]<0 and abs(Gm[i,j])>0.9999:
            assigned[j]=gid; grp.append(j)
    groups.append(grp)
Hs=state.reshape(-1,64)
print('state rank', np.linalg.matrix_rank(Hs,tol=1e-8))
for gid,g in enumerate(groups):
    rep=g[0]
    hr=Hs[:,rep]
    print('group',gid,'rep norm %.4g'%np.linalg.norm(hr))
    for j in g[1:]:
        hj=Hs[:,j]
        # regression hj = alpha hr
        alpha=(hr@hj)/(hr@hr)
        resid=np.linalg.norm(hj-alpha*hr)
        print('  member',j,'alpha %.6f'%alpha,'resid rel %.3g'%(resid/max(np.linalg.norm(hj),1e-30)))

import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=200)
for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh']); V=np.asarray(W[net+'_V'])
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
    print('===',net,'===')
    for gid,g in enumerate(groups):
        rep=g[0]
        b=Big[:,rep]
        scales=[]
        for j in g:
            s=(b@Big[:,j])/(b@b)
            scales.append(s)
        print('group',gid,'rep',rep,'members',g,'scales',np.round(scales,6))
        # print W_ih rows for members
        print(' W_ih rows rzn for rep:')
        print(Wi[rep], Wi[64+rep], Wi[128+rep])
        print(' b_ih:', bi[rep],bi[64+rep],bi[128+rep])
        print(' b_hh:', bh[rep],bh[64+rep],bh[128+rep])
        # W_hh rows for rep, grouped by other groups
        print(' W_hr row:', Wh[rep])
        print(' W_hz row:', Wh[64+rep])
        print(' W_hn row:', Wh[128+rep])

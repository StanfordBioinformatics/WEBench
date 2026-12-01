import numpy as np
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
    print('===',net,'=== groups:')
    for gid,g in enumerate(groups):
        rep=g[0]
        print('group',gid,'members',g)
        # scaling of each member relative to rep, using W_hh rows
        # For column j, Big[:,j] = s_j * Big[:,rep] (up to sign)
        # determine s_j by least squares
        b=Big[:,rep]
        for j in g:
            s=(b@Big[:,j])/(b@b)
            print('  member',j,'scale %.8f'%s)
        # check W_ih and biases also proportional
        print('  W_ih col norms', [float('%.4g'%np.linalg.norm(Wi[:,j])) for j in g])
        print('  b_ih rows? (per hidden unit: rows j, 64+j, 128+j)')
        print('   b_ih values', [float('%.4g'%bi[j]) for j in g], [float('%.4g'%bi[64+j]) for j in g], [float('%.4g'%bi[128+j]) for j in g])
        print('   b_hh values', [float('%.4g'%bh[j]) for j in g], [float('%.4g'%bh[64+j]) for j in g], [float('%.4g'%bh[128+j]) for j in g])

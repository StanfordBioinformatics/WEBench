for gid,g in enumerate(groups):
    rep=g[0]
    same=True
    for j in g:
        if not (np.allclose(Wi[rep],Wi[j]) and np.allclose(Wi[64+rep],Wi[64+j]) and np.allclose(Wi[128+rep],Wi[128+j])
                and np.allclose(Wh[rep],Wh[j]) and np.allclose(Wh[64+rep],Wh[64+j]) and np.allclose(Wh[128+rep],Wh[128+j])
                and np.allclose([bi[rep],bi[64+rep],bi[128+rep]],[bi[j],bi[64+j],bi[128+j]])
                and np.allclose([bh[rep],bh[64+rep],bh[128+rep]],[bh[j],bh[64+j],bh[128+j]])):
            same=False
            print('group',gid,'member',j,'differs from rep')
    print('group',gid,'all rows identical:',same)

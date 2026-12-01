import numpy as np

def find_groups(Wi, Wh, bi, bh, V):
    # units j and k are duplicates iff all their parameter rows match
    n = Wi.shape[1]  # 64
    # build feature vector per unit
    feats = []
    for j in range(n):
        f = np.concatenate([
            Wi[j], Wi[64+j], Wi[128+j],
            [bi[j], bi[64+j], bi[128+j]],
            Wh[j], Wh[64+j], Wh[128+j],
            [bh[j], bh[64+j], bh[128+j]],
        ])
        feats.append(f)
    feats=np.array(feats)
    # cluster identical rows
    groups=[]; assigned=-np.ones(n,int)
    for i in range(n):
        if assigned[i]>=0: continue
        gid=len(groups); assigned[i]=gid; grp=[i]
        for j in range(i+1,n):
            if assigned[j]<0 and np.allclose(feats[i],feats[j],atol=1e-12):
                assigned[j]=gid; grp.append(j)
        groups.append(grp)
    return groups

for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh']); V=np.asarray(W[net+'_V'])
    groups=find_groups(Wi,Wh,bi,bh,V)
    print(net,'groups:',len(groups),'sizes',[len(g) for g in groups])

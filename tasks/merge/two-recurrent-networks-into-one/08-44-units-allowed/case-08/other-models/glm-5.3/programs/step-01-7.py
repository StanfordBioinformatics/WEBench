import numpy as np
for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh']); V=np.asarray(W[net+'_V'])
    # Compare columns of the full state->parameter maps. Construct a big matrix
    # whose columns correspond to hidden units: rows = all rows of W_hh, V.
    Big=np.vstack([Wh,V])  # (196,64)
    # normalize columns and cluster by cosine similarity
    C=Big/np.maximum(np.linalg.norm(Big,axis=0),1e-300)
    Gm=C.T@C
    # group columns with |cos|>0.9999
    n=64; assigned=-np.ones(n,int); groups=[]
    for i in range(n):
        if assigned[i]>=0: continue
        grp=[i]; assigned[i]=len(groups)
        for j in range(i+1,n):
            if assigned[j]<0 and abs(Gm[i,j])>0.9999:
                assigned[j]=len(groups); grp.append(j)
        groups.append(grp)
    print(net,'num column groups',len(groups))
    print('group sizes',sorted([len(g) for g in groups],reverse=True)[:20])

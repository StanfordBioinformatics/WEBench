import numpy as np
rng=np.random.default_rng(0)
for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']); Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']); bh=np.asarray(W[net+'_b_hh'])
    print('\n===',net,'===')
    for gi,g in enumerate('rzn'):
        Wi_g=Wi[64*gi:64*(gi+1)]; Wh_g=Wh[64*gi:64*(gi+1)]
        bi_g=bi[64*gi:64*(gi+1)]; bh_g=bh[64*gi:64*(gi+1)]
        M=np.c_[Wi_g, Wh_g, bi_g[:,None], bh_g[:,None]]
        s=np.linalg.svd(M,compute_uv=False)
        print(g,'rank',np.linalg.matrix_rank(M,tol=1e-10),'sv',np.round(s[:15],6),'min %.3g'%s[-1])
    V=np.asarray(W[net+'_V'])
    s=np.linalg.svd(V,compute_uv=False)
    print('V sv',np.round(s,6))

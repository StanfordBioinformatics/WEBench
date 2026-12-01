import numpy as np
for net in 'AB':
    Wh=np.asarray(W[net+'_W_hh'])
    Gh=Wh  # 192x64, all three gates' hidden maps
    U,S,Vt=np.linalg.svd(Gh)
    print(net,'G_h rank',np.sum(S>1e-10*S[0]),'sv',np.round(S[:15],8))

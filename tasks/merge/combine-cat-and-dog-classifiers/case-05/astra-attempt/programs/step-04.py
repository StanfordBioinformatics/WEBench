# WHY: Complete the weight-only connectivity report after correcting a norm-axis error.
import numpy as np
D=np.load('/work/sources.npz')
for s in 'AB':
    c3=np.sqrt(np.sum(D[s+'_c3_W']**2,axis=(1,2,3)))
    c4=D[s+'_c4_W'][:,0,:,0]
    c5=D[s+'_c5_W']
    fc=D[s+'_fc_W']
    n5=np.sqrt(np.sum(c5**2,axis=(1,2,3)))
    H=D[s+'_head_W']; H=H-H.mean(0)
    print('\n',s,'channels: index c3norm c4sum c4bias c5norm c5sum fc_colnorm')
    print(np.round(np.stack([np.arange(128),c3,c4.sum(1),D[s+'_c4_b'],n5,
                            c5.sum((1,2,3)),np.linalg.norm(fc,axis=0)],1),3))
    print(s,'fc: index norm rowsum bias head_contrastnorm')
    print(np.round(np.stack([np.arange(64),np.linalg.norm(fc,axis=1),fc.sum(1),
                            D[s+'_fc_b'],np.linalg.norm(H,axis=0)],1),3))
    print('counts c3 norms below .65/.75/.85',[(c3<t).sum() for t in [.65,.75,.85]])
    print('counts c5 norms below .7/.9/1.0',[(n5<t).sum() for t in [.7,.9,1.]])
    print('c3 weak AND c5 weak',int(((c3<.75)&(n5<.9)).sum()))

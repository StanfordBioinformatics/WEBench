# WHY: Inspect class-pair structure in head weight columns, without inputs or network activations.
import numpy as np
cats=[2,5,6,7];dogs=[0,1,3,4]
for name,A in [('fc2',np.asarray(W['fc2_w'])),
               ('head product',W['fc2_w']@W['fc1_w'])]:
    B=A[cats]
    common=B.mean(0)-A[dogs].mean(0)
    C=B-B.mean(0)
    strength=np.linalg.norm(C,axis=0)
    pairs=np.zeros((4,4));pairs_all=np.zeros((4,4))
    for t in range(A.shape[1]):
        inds=np.argsort(C[:,t])[-2:]
        x,y=sorted(inds)
        pairs_all[x,y]+=strength[t]**2
        if common[t]>0:
            pairs[x,y]+=strength[t]**2
    print(name,'pair mass, cat-favored columns:\n',np.round(pairs,4))
    print(name,'pair mass, all columns:\n',np.round(pairs_all,4))
    ix=np.where(common>0)[0]
    ix=ix[np.argsort(strength[ix])[::-1]][:24]
    print('Strong cat-favored columns: index, centered cat weights')
    for t in ix:
        print(int(t),np.round(C[:,t],3))
    # Weight-column correlations after removing shared species direction.
    print('Centered Gram:\n',np.round(C@C.T,4))

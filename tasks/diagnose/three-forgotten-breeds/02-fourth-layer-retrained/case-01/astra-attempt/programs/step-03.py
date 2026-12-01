# WHY: Compare weight-only class projections of conv4's spatial components and remove nuisance correlations between weight tensors.
import numpy as np
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
D=dd['signed']; K=dd['K']; V=z['conv4_w']; b=z['conv4_b']
print('conv4 kernel position means\n',V.mean((0,1)))
print('conv4 kernel position std\n',V.std((0,1)))
print('center diagonal:',np.array([V[i,i%24,1,1] for i in range(96)]).round(3))
M=[]
for g in range(4):
    M.append(V[g*24:(g+1)*24].reshape(24,-1))
for name in ['signed','relu_back','pos_head','signed_center_channels']:
    D=dd[name]
    print('\nDIRECTION',name)
    for part in ['full','DC','HF','center','offcenter']:
        energy=np.zeros(16)
        for g in range(4):
            T=V[g*24:(g+1)*24].copy()
            if part=='DC': T=np.repeat(T.mean((2,3),keepdims=True),9,2)
            if part=='HF': T=T-T.mean((2,3),keepdims=True)
            if part=='center': T=T[:,:,1,1]
            if part=='offcenter':
                T=T.reshape(24,24,9)[:,:,[0,1,2,3,5,6,7,8]]
            energy+=np.sum((D[:,g*24:(g+1)*24]@T.reshape(24,-1))**2,1)
        print(part, np.sqrt(energy))
    for xname, X in [('DC',K.sum(1)[:,None]),('DC+upbias',np.column_stack([K.sum(1),K@z['conv3_b']])),
                     ('DC+norm',np.column_stack([K.sum(1),np.linalg.norm(V.reshape(96,-1),axis=1)]))]:
        X=np.column_stack([np.ones(96),X])
        co=np.linalg.lstsq(X,b,rcond=None)[0]; residual=b-X@co
        print('bias residual '+xname,'coef',co,'scores',D@residual)
S=(K+K.T)/2
ev,U=np.linalg.eigh(S)
print('\nsymmetric eigenvalues',ev)
print('lowest eigendirection class alignments\n',dd['signed']@U[:,:8])
print('conv4 group singular values')
for m in M: print(np.linalg.svd(m,compute_uv=False))

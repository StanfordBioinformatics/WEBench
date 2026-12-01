# WHY: Use regressions exclusively between weight tensors to separate nuisance offset structure and compare changed versus unchanged layers.
import numpy as np
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=dd['K']; b=z['conv4_b']; D=dd['signed']
U=z['conv3_w'].reshape(96,-1)
features={
    'sum':np.ones((96,1)),
    'sum_bias':np.column_stack([np.ones(96),z['conv3_b']]),
    'sum_norm':np.column_stack([np.ones(96),np.linalg.norm(U,axis=1)]),
    'sum_bias_DC':np.column_stack([np.ones(96),z['conv3_b'],U.sum(1)]),
    'sum_bias_DC_norm':np.column_stack([np.ones(96),z['conv3_b'],U.sum(1),np.linalg.norm(U,axis=1)]),
    'richer':np.column_stack([np.ones(96),z['conv3_b'],U.sum(1),np.linalg.norm(U,axis=1),
                             (U**2).sum(1),np.maximum(U,0).sum(1),np.linalg.norm(z['conv3_w'].sum((2,3)),axis=1)])
}
for name,X0 in features.items():
    for groups in [False,True]:
        X=K@X0
        if groups:
            Xi=[]
            for g in range(4):
                a=np.zeros((96,X.shape[1]+1))
                a[24*g:24*(g+1),0]=1
                a[24*g:24*(g+1),1:]=X[24*g:24*(g+1)]
                Xi.append(a)
            X=np.concatenate(Xi,1)
        else: X=np.column_stack([np.ones(96),X])
        r=b-X@np.linalg.lstsq(X,b,rcond=1e-8)[0]
        R=np.linalg.solve(D@D.T+.1*np.eye(16),D)
        print(name,'group-specific',groups,'residual std',round(r.std(),3))
        print('align',D@r)
        print('ridge class coef',R@r)
# Untouched-layer comparisons use the same DC offset residual construction.
C=z['fc2_w']-z['fc2_w'].mean(0); dirs={6:C@z['fc1_w']}
dirs[5]=dirs[6]@z['conv6_w'].sum((2,3))
dirs[4]=dirs[5]@z['conv5_w'].sum((2,3))
for l in [4,5,6]:
    V=z[f'conv{l}_w'].reshape(z[f'conv{l}_w'].shape[0],-1)
    X=np.column_stack([np.ones(len(V)),V.sum(1),np.linalg.norm(V,axis=1)])
    bl=z[f'conv{l}_b']
    r=bl-X@np.linalg.lstsq(X,bl,rcond=None)[0]
    dl=dirs[l]; dl-=dl.mean(0); dl/=np.linalg.norm(dl,axis=1,keepdims=True)
    R=np.linalg.solve(dl@dl.T+.1*np.eye(16),dl)
    print('layer',l,'bias residual norm',np.linalg.norm(r),'direction scores',dl@r,'ridge',R@r)

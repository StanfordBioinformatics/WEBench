# WHY: Project fc1 against weight-derived directions orthogonal to dominant frozen-convolution modes, looking for head-only class shifts.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
one=np.ones(128)
X=np.column_stack([np.ones(128),V.T])
kernels={
    'full':K.reshape(128,-1),
    'spatial sum':K.sum((2,3)),
    'row normalized':K.reshape(128,-1)/np.linalg.norm(K.reshape(128,-1),axis=1,keepdims=True)
}
for name,B in kernels.items():
    U,sv,_=np.linalg.svd(B,full_matrices=False)
    print('\n',name,'singulars',sv[:16])
    print('ones alignment',U[:,:12].T@one/np.sqrt(128))
    for r in [0,2,4,6,8,10,12,16,24,32,48]:
        q=one-U[:,:r]@(U[:,:r].T@one)
        s=A@q/(q@q)
        coef=np.linalg.lstsq(X,s,rcond=None)[0][1:]
        print(r,'effN',round(q@q,1),'coefficients',coef)

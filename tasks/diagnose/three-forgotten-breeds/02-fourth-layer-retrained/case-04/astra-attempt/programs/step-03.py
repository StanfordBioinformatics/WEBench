# WHY: Decompose relationships among weights and biases, including BN-like centering and class-axis transfer.
import numpy as np
W=np.load('/work/weights_copy.npz'); T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=T['K']; b=W['conv4_b']; s=K.sum(1)
print('conv4 bias versus row sum: corr',np.corrcoef(b,s)[0,1])
Z=np.stack([s,np.ones(96)],1); coef=np.linalg.lstsq(Z,b,rcond=None)[0]; r=b-Z@coef
print('centering coeff, intercept',coef,'residual sd',r.std())
for mode in ['signed','positive_steps','positive_head','positive_fc1']:
    E=T[mode]; E/=np.linalg.norm(E,axis=1,keepdims=True)
    print(mode,'bias residual alignment:', E@r)
    print(' at centering 0.4, 0.6, 0.8, 1:')
    print(np.stack([E@(b+t*s) for t in [.4,.6,.8,1]],1))
print('conv4 row norms', np.linalg.norm(W['conv4_w'].reshape(96,-1),axis=1).reshape(4,24))
print('fc2 row norms',np.linalg.norm(W['fc2_w'],axis=1))
C=W['fc2_w']-W['fc2_w'].mean(0)
for name,M in [('fc2',C),('fc1',C@W['fc1_w']),('conv6',C@W['fc1_w']@W['conv6_w'].sum((2,3))),('conv5',T['signed'])]:
    print(name, 'direction norms',np.linalg.norm(M,axis=1))
    print(name,'positive fractions',np.maximum(M,0).sum(1)/np.abs(M).sum(1))
# Full-kernel inner product between each class direction's same-channel transport and conv4.
for mode in ['signed','positive_steps']:
    E=T[mode]; E/=np.linalg.norm(E,axis=1,keepdims=True)
    out=[]
    for j in range(16):
        vals=[]
        for kh in range(3):
            for kw in range(3):
                V=np.zeros((96,96))
                for g in range(4): V[g*24:g*24+24,g*24:g*24+24]=W['conv4_w'][g*24:g*24+24,:,kh,kw]
                vals.append(E[j]@V@E[j])
        out.append(vals)
    print(mode,'class bilinear alignment per kernel position',np.array(out))
np.savez('/work/centering.npz',residual=r,coef=coef)

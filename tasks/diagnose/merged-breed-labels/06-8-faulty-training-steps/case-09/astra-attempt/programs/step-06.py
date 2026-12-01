# WHY: Estimate class-specific output-weight offsets after projecting out shared incoming-weight structure.
import numpy as np
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']
U=np.load('/work/head_svd.npz')['U']
one=np.ones(128)
print('Offsets are regression intercepts of fc2 rows against fc1 singular directions.')
for k in [0,1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64]:
    Q=U[:,:k]
    q=one-Q@(Q.T@one)
    mu=V@q/(q@q)
    resid=V-(V@Q)@Q.T-mu[:,None]*q
    sd=np.sqrt(np.sum(resid**2,axis=1)/max(1,127-k)/(q@q))
    print('k',k,'effective n',round(q@q,1),
          '\n offsets',np.round(mu,5),'\n SE',np.round(sd,5))
print('fc1 singular-direction class loadings:')
for k in range(8):
    print(k, 'mean loading',round(U[:,k].mean(),5),'class',np.round(V@U[:,k],4))

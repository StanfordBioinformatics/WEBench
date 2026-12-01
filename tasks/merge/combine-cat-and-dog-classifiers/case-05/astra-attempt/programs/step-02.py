# WHY: Measure filter similarities, matrix ranks, and channel norms without running any network.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load('/work/sources.npz')
for layer in ['c1','c2','c3','c4','c5','fc']:
    X=D['A_'+layer+'_W'].reshape(len(D['A_'+layer+'_b']),-1)
    Y=D['B_'+layer+'_W'].reshape(len(D['B_'+layer+'_b']),-1)
    print('\n',layer)
    for name,Z in [('A',X),('B',Y)]:
        norms=np.linalg.norm(Z,axis=1)
        C=Z@Z.T/(norms[:,None]*norms[None,:])
        np.fill_diagonal(C,-1)
        sv=np.linalg.svd(Z,compute_uv=False)
        cum=np.cumsum(sv**2)/sum(sv**2)
        print(name,'row norm quantiles',np.round(np.quantile(norms,[0,.1,.25,.5,.75,.9,1]),3),
              'nearest cosine',np.round(np.quantile(C.max(1),[0,.25,.5,.75,1]),3),
              'ranks 90/95/99',np.searchsorted(cum,[.9,.95,.99])+1)
    C=X@Y.T/(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(Y,axis=1)[None,:])
    i,j=linear_sum_assignment(-C)
    print('cross cosine assignment',np.round(np.quantile(C[i,j],[0,.25,.5,.75,1]),3))
for s in 'AB':
    K=D[s+'_c4_W'][:,0,:,0]; b=D[s+'_c4_b']
    print('\n',s,'c4 kernel sums',np.round(np.quantile(K.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    print('c4 biases',np.round(np.quantile(b,[0,.1,.25,.5,.75,.9,1]),3))
    print('c4 all negative',np.where(K.max(1)<=0)[0])
    print('fc negative row sums',np.round(np.quantile(D[s+'_fc_W'].sum(1),[0,.1,.25,.5,.75,.9,1]),3))
    for l in ['c1','c2','c3','c5']:
        Z=D[s+'_'+l+'_W']
        print(l,'spatial sum / frob',round(np.linalg.norm(Z.sum(axis=(-1,-2)))/np.linalg.norm(Z),3),
              'bias quantiles',np.round(np.quantile(D[s+'_'+l+'_b'],[0,.25,.5,.75,1]),3))

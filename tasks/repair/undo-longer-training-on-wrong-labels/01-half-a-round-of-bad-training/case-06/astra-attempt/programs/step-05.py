# WHY: Compare raw head-weight statistics under analytic output-offset hypotheses; regress only between supplied weight tensors.
import numpy as np
from scipy.optimize import least_squares
w=np.load('/work/original.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']
r=A.mean(1)
don=np.array([0,3,6,7,8,10]); rec=np.array([1,2]); una=np.array([4,5,9,11])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for offset in [0,.015,.025,.035]:
    D=C.copy()
    D[don]+=offset
    D[rec]-=offset
    top=D.argmax(0)
    print('\nOUTPUT OFFSET',offset)
    for inds in [don,rec,una]:
        ids=np.isin(top,inds)
        print('group',inds,'count',ids.sum(),'r mean/std',r[ids].mean(),r[ids].std(),
              'Astd',A[ids].std(1).mean(),'bmean',b[ids].mean(),
              'Cstd',D[:,ids].std(0).mean())
    for j in range(12):
        ids=top==j
        print(j,ids.sum(),round(r[ids].mean(),5) if ids.any() else None,end='; ')
    print()
    T=np.stack([D[1]-D[[0,3,6]].mean(0),D[2]-D[[7,8,10]].mean(0)],1)
    # Symmetric weight descriptors are controls, not activation estimates.
    Z=np.column_stack([np.ones(128),D.std(0),D.mean(0),D.max(0),A.std(1)])
    X=np.column_stack([Z,T])
    beta=np.linalg.lstsq(X,r,rcond=None)[0]
    print('linear control + group-contrast coefficients',beta, 'resid std',np.std(r-X@beta))
    # Class-selective contrast, formed algebraically from output weights.
    E=D-D.mean(0)
    q=np.maximum(E,0)
    dif=D[np.argmax(w['mislabel_matrix'],axis=1)]-D
    f=np.sum(q*dif,axis=0)/(q.sum(0)+1e-12)
    beta=np.linalg.lstsq(np.column_stack([Z,f]),r,rcond=None)[0]
    print('positive-weight contrast control coefficients',beta,'resid std',
          np.std(r-np.column_stack([Z,f])@beta),'contrast mean/std',f.mean(),f.std())

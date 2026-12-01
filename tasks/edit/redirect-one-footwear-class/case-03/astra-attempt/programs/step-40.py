# WHY: Inspect the weight-selected low-shoe filters and their fixed output affinities, without any data evaluation.
import numpy as np
d=np.load('/work/source_weights.npz');A=d['W1'];B=d['W2'];C=d['W3']
F=B@A
for j in [105,46,66,4,82,81,104]:
    print('unit',j,'b2',d['b2'][j],'row sum',B[j].sum(),'row norm',np.linalg.norm(B[j]))
    print('output column',np.round(C[:,j],3))
    q=F[j].reshape(7,4,7,4).mean((1,3))
    print(np.round(q*100).astype(int))

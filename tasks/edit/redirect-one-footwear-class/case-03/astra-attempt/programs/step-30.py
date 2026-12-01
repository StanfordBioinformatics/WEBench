# WHY: Cross-check semantic interpretation using alternative weight-only receptive-field decompositions.
import numpy as np
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
# Both operations act on weight rows, not on data or chosen image inputs.
decoder=np.linalg.solve(A@A.T+0.05*np.eye(128),A)
for j in [14,102,22,122,97,38,16,43,117]:
    print('unit',j,'output5,7',np.round(C[[5,7],j],3))
    for name,f in [('positive_paths',np.maximum(B[j],0)@A),
                   ('whitened',B[j]@decoder)]:
        q=f.reshape(7,4,7,4).mean((1,3))
        q=q/(np.max(np.abs(q))+1e-12)
        print(name,np.round(q*9).astype(int),sep='\n')

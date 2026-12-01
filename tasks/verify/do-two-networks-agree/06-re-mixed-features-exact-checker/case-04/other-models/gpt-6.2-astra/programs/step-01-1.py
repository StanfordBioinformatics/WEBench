# WHY: Inspect the weight and bias coefficients to plan exact affine-expression arithmetic.
import numpy as np
for n in 'AB':
    for l in range(1,5):
        for t in 'Wb':
            k=f'{n}_{t}{l}'
            a=W[k]
            den=max(float(v).as_integer_ratio()[1] for v in np.unique(a))
            print(k,'shape',a.shape,'nnz',np.count_nonzero(a),'range',a.min(),a.max(),'largest denom',den,'num vals',len(np.unique(a)))
            if t=='W':
                print('  row nnz range/median',np.count_nonzero(a,axis=1).min(),np.median(np.count_nonzero(a,axis=1)),np.count_nonzero(a,axis=1).max())

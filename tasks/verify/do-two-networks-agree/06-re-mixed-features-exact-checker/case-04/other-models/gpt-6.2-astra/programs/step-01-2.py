# WHY: Inspect the weights and biases to plan exact affine-expression arithmetic.
import numpy as np
for n in 'AB':
    for l in range(1,5):
        for t in 'Wb':
            k=f'{n}_{t}{l}'
            a=W[k]
            den=max(float(v).as_integer_ratio()[1] for v in np.unique(a))
            print(k,'shape',a.shape,'nnz',np.count_nonzero(a),'range',a.min(),a.max(),'largest denom',den,'num vals',len(np.unique(a)))
            if t=='W':
                r=np.count_nonzero(a,axis=1)
                print('  row nnz min/median/max',r.min(),np.median(r),r.max())

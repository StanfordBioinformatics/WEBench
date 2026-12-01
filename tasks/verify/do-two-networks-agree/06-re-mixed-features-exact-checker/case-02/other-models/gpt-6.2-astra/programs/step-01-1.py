# WHY: Inspect the weight arrays' sparsity and dyadic ranges to plan exact symbolic analysis.
import numpy as np
for N in ('A','B'):
    for l in range(1,5):
        mat=W[f'{N}_W{l}']; b=W[f'{N}_b{l}']
        den=max(v.as_integer_ratio()[1] for v in np.r_[mat.ravel(),b])
        print(N,l,"nnz",np.count_nonzero(mat),"row nnz min/median/max",np.percentile(np.count_nonzero(mat,axis=1),[0,50,100]),"matrix range",mat.min(),mat.max(),"bias range",b.min(),b.max(),"denom",den)

# WHY: Analyze an argmax-invariant, weight-only affine compression objective; no network outputs enter this calculation.
import numpy as np
T=np.load('/work/design.npz'); S=np.load('/work/moments.npz')
L=T['L']; cov=S['cov']; R=np.linalg.cholesky(cov)
M=L@R
J=np.ones((12,12))/12
H=np.eye(12)-J
# For each output metric, find the optimal rank-10 input row-space from weight SVD.
# Report only tensor approximation norms, not measured network behavior.
for common_weight in [1., .5, .2, .1, .05, .02, .01, .001, 0.]:
    metric=H+np.sqrt(common_weight)*J
    _,_,vh=np.linalg.svd(metric@M,full_matrices=False)
    Q=vh[:10].T
    Mhat=(M@Q)@Q.T
    err=M-Mhat
    print('common_weight',common_weight,
          'full affine RMS',np.linalg.norm(err)/np.sqrt(12),
          'centered affine RMS',np.linalg.norm(H@err)/np.sqrt(12),
          'common affine RMS',np.linalg.norm(J@err)/np.sqrt(12))

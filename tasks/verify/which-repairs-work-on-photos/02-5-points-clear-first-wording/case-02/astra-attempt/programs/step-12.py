# WHY: Recover candidate 6's exact linear transformation of the source output weights and its group-specific strengths.
import numpy as np
from fractions import Fraction
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
T=np.linalg.lstsq(B[:,:128].T,D2[6,:,:128].T,rcond=None)[0].T
print("weight-only fit residual",np.linalg.norm(D2[6,:,:128]-T@B[:,:128]))
print("output row transform delta\n",T)
print("eigenvalues I+T",np.linalg.eigvals(np.eye(12)+T))
print("bias residual",D2[6,:,-1]-T@B[:,-1])
removed=np.array([0,1,2,3,5,7,8,9,11])
targets=np.array([4,6,10])
print("removed-block coefficients\n",T[:,removed])
print("median removed-block coefficient and simple rational",[
    (j,float(np.median(T[j,removed])),str(Fraction(float(np.median(T[j,removed]))).limit_denominator(1000))) for j in range(12)])
# Remove the exact row-wise common shift; compare the remaining transform to projections onto target-row span.
means=T[:,removed].mean(axis=1)
R=D2[6,:,:128]-means[:,None]*B[removed,:128].sum(axis=0)
print("target-span residual",np.linalg.norm(R-T[:,targets]@B[targets,:128]))
print("symmetry of class-coordinate transformation",np.linalg.norm(T-T.T))
print("candidate6 bias edit ratios",D2[6,:,-1]/D2[6,0,-1])
# Compare first-layer edit to direct mean-column removal exactly.
E=-.5*A[:,:128].mean(axis=1)[:,None]*np.ones((1,128))
print("fc1 demeaning residual",np.linalg.norm(D1[6,:,:128]-E),np.linalg.norm(D1[6,:,-1]))

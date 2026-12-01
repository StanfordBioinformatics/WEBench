# WHY: Compare folded biases against spatially summed weight matrices.
# These least-squares calculations use only supplied parameter tensors.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=3,suppress=True,linewidth=150)
D={}
for i in [2,3,4,5,6]:
    K=W[f"conv{i}_w"]
    M=K.sum((2,3))
    if i==4:
        A=np.zeros((96,96))
        for g in range(4):
            A[g*24:(g+1)*24,g*24:(g+1)*24]=M[g*24:(g+1)*24]
        M=A
    b=W[f"conv{i}_b"]
    lam=.03*np.linalg.norm(M,2)**2
    # Regularized nonnegative parameter-to-parameter comparison.
    A=np.vstack((M,np.eye(M.shape[1])*np.sqrt(lam)))
    y=np.r_[-b,np.zeros(M.shape[1])]
    z=lsq_linear(A,y,bounds=(0,np.inf),tol=1e-10).x
    print("layer",i,"bias rms",np.sqrt(np.mean(b*b)),
          "residual rms",np.sqrt(np.mean((M@z+b)**2)),
          "direction quantiles",np.quantile(z,[0,.25,.5,.75,1]))
    D[f"base{i-1}"]=z
    if i==2: print("first-layer baseline direction:",z)
np.savez("/work/bias_directions.npz",**D)

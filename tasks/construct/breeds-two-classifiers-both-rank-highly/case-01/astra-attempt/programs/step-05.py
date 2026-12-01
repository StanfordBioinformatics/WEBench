# WHY: Solve weight-only affine centering equations S*m ≈ -b to assess whether folded biases support channel-offset correction.
import numpy as np
from scipy.optimize import lsq_linear
S=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
save={}
for prev,nxt in [("t2_b1","t2_b2"),("t2_b2","t2_b3"),("t2_b3","t2_b4"),
                 ("t1_conv1","t1_conv2"),("t1_conv2","t1_conv3")]:
    A=S[nxt+"_w"].sum(axis=(2,3)); b=S[nxt+"_b"]
    ridge=0.05*np.linalg.norm(A,ord="fro")**2/A.shape[1]
    # Unit offset is a fixed regularizer, not an activation measurement.
    aug=np.vstack([A,np.sqrt(ridge)*np.eye(A.shape[1])])
    rhs=np.r_[-b,np.sqrt(ridge)*np.ones(A.shape[1])]
    m=lsq_linear(aug,rhs,bounds=(0,np.inf),tol=1e-11).x
    print(prev,"offset",m)
    print("residual RMS",np.sqrt(np.mean((A@m+b)**2)), "original bias RMS",np.sqrt(np.mean(b*b)),
          "range",m.min(),np.median(m),m.max())
    save[prev+"_offset"]=m
np.savez("/work/affine_offsets.npz",**save)

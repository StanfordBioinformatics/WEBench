# WHY: Examine algebraic relationships among folded first-layer weights and biases.
import numpy as np
D=np.load("/work/source_arrays.npz")
w=D["conv1_w"]
dc=w.sum((2,3))
b=D["conv1_b"]
for intercept in (False,True):
    X=np.column_stack([-dc,np.ones(32)]) if intercept else -dc
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    r=b-X@coef
    print("Intercept:",intercept,"coefficients:",coef,
          "weight residual rms:",np.sqrt(np.mean(r*r)))
    print("Implied RGB centre in [0,1]:",.5+.25*coef[:3])
    print("residual range:",r.min(),r.max())
# Describe low-rank spatial/color structure using weight decompositions only.
s=np.linalg.svd(w.reshape(32,45),compute_uv=False)
print("conv1 singular values:",s)
flatcolor=w.transpose(0,2,3,1).reshape(-1,3)
print("Color weight Gram:",flatcolor.T@flatcolor)

# WHY: Factor folded convolution biases against spatial weight sums.
# This uses only stored weight tensors, not observations or network behavior.
import numpy as np
D=np.load('/work/source_arrays.npz')
w=D['conv1_w']
dc=w.sum((2,3))
b=D['conv1_b']
for intercept in [False, True]:
    X=np.column_stack([-dc,np.ones(32)]) if intercept else -dc
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    residual=b-X@coef
    print("shared BN offset",intercept,
          "coefficients",coef,
          "inferred RGB center",(coef[:3]+2)/4,
          "bias residual RMS",np.sqrt(np.mean(residual**2)))
    if intercept:
        print("residuals",np.round(residual,3))
S=np.load('/work/regularized_spatial_inverse.npz')
Q=S['Q']
C=0.9*np.ones((3,3))+0.1*np.eye(3)
ww=w.reshape(32,3,15)
energy=np.einsum('oci,cd,ij,odj->o',ww,C,Q,ww)
print("Source filter energies in stated kernel metric:",np.round(energy,3))
print("Median energy",np.median(energy))

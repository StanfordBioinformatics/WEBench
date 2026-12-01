# WHY: Test algebraic consistency of a low-rank attenuation mechanism using
# class-weight directions and conv5 bias weights only.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
r=S["residual_0.1_0.15"]
raw=np.load("/work/raw_class_templates.npz")
for key in raw.files:
    T=np.maximum(raw[key],0)
    T/=np.linalg.norm(T,axis=1,keepdims=True)
    print(key, "template dot conv5 bias",T@W["conv5_b"])
    for pair in [(2,5),(5,8)]:
        D=T[list(pair)].T
        a,e=nnls(-D,r)
        coeff=D.T@W["conv5_b"]
        k=-a/coeff
        print(pair,"residual amplitudes",a,"implied attenuation coefficients",k,
              "template overlap",float(D[:,0]@D[:,1]))

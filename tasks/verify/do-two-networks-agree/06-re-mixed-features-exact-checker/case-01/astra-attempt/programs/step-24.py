# WHY: Save the counterexample and bound float64 forward-rounding error over the
# entire input box. This computes bounds only, not activations at the witness.
import numpy as np
from fractions import Fraction as F
x=np.load('/work/region_lp_candidate.npy')[0].astype(np.float64)
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(np.abs(x)<=1)
z=np.zeros((3,256),dtype=np.float64)
one=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',verdict=np.array([0.],dtype=np.float64),x=x,
         a_kind=z,a_group=z,a_scale=one,
         b_kind=z,b_group=z,b_scale=one)
print('Saved counterexample coordinates:',x.tolist())
u=F(1,2**53)
tiny=F(1,2**1074)
errors={}
for N in 'AB':
    M=[F(1)]*16  # Uniform exact magnitude bounds on the whole domain.
    E=[F(0)]*16  # Inputs are the exact float64 values supplied.
    for layer in range(1,5):
        weights=W[f'{N}_W{layer}']
        biases=W[f'{N}_b{layer}']
        k=2*weights.shape[1]+3
        gamma=k*u/(1-k*u)
        MM=[];EE=[]
        for row,b in zip(weights,biases):
            t=F(abs(float(b)))
            propagated=F(0)
            for j in np.flatnonzero(row):
                w=F(abs(float(row[j])))
                t+=w*M[j]
                if E[j]:propagated+=w*E[j]
            # ReLU is 1-Lipschitz; applying it adds no rounding error.
            err=propagated+gamma*(t+propagated)+k*tiny*(1+gamma)
            MM.append(t);EE.append(err)
        M,E=MM,EE
    errors[N]=E[0]
    print(N,'whole-box output rounding-error bound',float(E[0]))
observed=F(363.91022572237307)-F(362.8541713953682)
lower=observed-errors['A']-errors['B']
print('Observed gap',float(observed))
print('Conservative exact-gap lower bound',float(lower))
assert lower>1

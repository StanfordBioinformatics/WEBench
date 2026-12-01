# WHY: Apply an exact coordinate scaling to the weights, exposing timer and event equations without evaluating transitions.
import numpy as np
import sympy as sp
S = np.load("/work/source_arrays.npz")
idx = np.array([12,5,13,9,14,8,19,10,0,3,7,17,11,2])
scale = np.array([1/16,1/4,8,1,32,4,1/32,1/16,1/8,1/8,4,2,1/32,1/16])
names = ["u13","p13","u11","p11","u7","p7","E","a","A","G","D","bcount","B","Z"]
excluded = sorted(set(range(20))-set(idx))
assert np.all(S["W"][np.ix_(idx, excluded)] == 0)
assert np.all(S["V"][:,excluded] == 0)
M = scale[:,None]*S["W"][np.ix_(idx,idx)]/scale[None,:]
bias = scale*S["b"][idx]
initial = scale*S["h0"][idx]
readout = S["V"][:,idx]/scale[None,:]
syms = sp.symbols(" ".join(names))
for i,name in enumerate(names):
    expr = sum(sp.Rational(float(M[i,j]))*syms[j] for j in range(len(idx))) + sp.Rational(float(bias[i]))
    print(f"{name}' = relu({expr}); initial coordinate = {initial[i]}")
print("Readout equations:")
for j in range(4):
    expr = sum(sp.Rational(float(readout[j,k]))*syms[k] for k in range(len(idx))) + sp.Rational(float(S["c"][j]))
    print(j, expr)
np.savez("/work/normalized_weights.npz", W=M, b=bias, V=readout, c=S["c"], h0=initial)

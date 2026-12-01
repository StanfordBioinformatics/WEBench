# WHY: Algebraically normalize the source weights to expose integer counter equations.
import numpy as np
names = ["a","pa","za","b","pb","zb","c","pc","zc","d","pd","zd",
         "e","u","pu","g","v","pv","gate_d","gate_b","gate_c"]
idx = np.array([4,0,12,11,6,20,16,8,15,17,13,3,5,19,14,1,18,2,7,10,9])
scale = np.array([4,1,1/8,16,1,1/2,8,1,1,1/4,4,1/16,
                  32,2,16,1/4,8,32,16,2,16], dtype=np.float64)
A = scale[:,None] * W["W"][np.ix_(idx,idx)] / scale[None,:]
b = scale * W["b"][idx]
V = W["V"][:,idx] / scale[None,:]
h0 = scale * W["h0"][idx]
for i, name in enumerate(names):
    terms = [f"{A[i,j]:g}*{names[j]}" for j in np.flatnonzero(A[i])]
    print(f"{name}' = ReLU({' + '.join(terms)} + {b[i]:g}); initial={h0[i]:g}")
for i in range(4):
    print("output", i, [(names[j], V[i,j]) for j in np.flatnonzero(V[i])],
          "bias", W["c"][i])
np.savez("/work/normalized_source.npz", W=A, b=b, V=V, c=W["c"], h0=h0)
np.save("/work/source_input.npy", np.asarray(W["h0"])[None,:])

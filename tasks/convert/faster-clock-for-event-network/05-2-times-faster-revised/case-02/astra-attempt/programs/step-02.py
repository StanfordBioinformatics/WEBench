# WHY: Transform the weights into interpretable coordinates; this is a
# weight-space change of basis, not an evaluation of the recurrence.
import numpy as np
names = [
    "qA","zA","rA", "qB","zB","rB", "qC","zC","rC",
    "qD","zD","rD", "I","qE","zE","J","qF","zF","K","L"
]
indices = np.array([10,2,19, 4,9,6, 5,3,18, 16,13,7,
                    14,12,8,17,15,0,1,11])
scales = np.array([2,1/4,1/32, 1/2,8,1/32, 1,1,32,
                   1/8,1/2,1/4, 1/4,4,1/8,16,32,1/2,1/4,1/16])
A = scales[:,None] * W["W"][np.ix_(indices,indices)] / scales[None,:]
d = scales * W["b"][indices]
s = scales * W["h0"][indices]
O = W["V"][:,indices] / scales[None,:]
for i, name in enumerate(names):
    terms = [f"{A[i,j]:g}*{names[j]}" for j in np.flatnonzero(A[i])]
    print(f"{name}' = relu(" + " + ".join(terms) + f" + ({d[i]:g}))")
print("Transformed supplied h0:", dict(zip(names, s.tolist())))
print("Output weights:", O)
print("Output biases:", W["c"])
np.savez("/work/normalized_source.npz", W=A, b=d, V=O,
         c=W["c"], h0=s, names=np.array(names))

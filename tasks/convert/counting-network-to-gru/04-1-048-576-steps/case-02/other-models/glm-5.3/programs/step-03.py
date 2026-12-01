# WHY: The variable W resolved to a NpzFile wrapper; load _public.npz directly and dump all source arrays.
import numpy as np
z = np.load('/work/_public.npz')
print("keys:", list(z.keys()))
W = z['W']; U = z['U']; b = z['b']; V = z['V']; c = z['c']
print(W.shape, U.shape, b.shape, V.shape, c.shape)
n = W.shape[0]
print("b:"); print(np.array2string(b, precision=10, max_line_width=200))
print("c:", c)
print("V:"); print(np.array2string(V, precision=10, max_line_width=250))
print("U:"); print(np.array2string(U, precision=10, max_line_width=250))
print("--- W rows (nonzeros) ---")
for i in range(n):
    nz = np.nonzero(W[i])[0]
    s = " ".join("%d:%g" % (j, W[i,j]) for j in nz)
    print("row %2d b=%-14g | %s" % (i, b[i], s))

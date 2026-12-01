# WHY: Undo power-of-two rescalings algebraically and record the source's canonical equations.
import numpy as np
s = np.ones(52)
scales = {
0:.25,1:2,2:1,3:16,4:8,5:.25,6:.25,7:4,8:8,9:2,10:1,11:16,
12:.5,13:2,14:.125,15:4,16:1,17:.0625,18:16,19:.5,20:1,21:.25,
22:1,23:.125,24:1,25:.125,26:8,27:4,28:2,29:16,30:.125,31:16,
32:8,33:2,34:.125,35:.125,36:2,37:4,38:.5,39:16,40:8,41:.125,
42:.5,43:8,44:.0625,45:2,46:1,47:8,48:.125,49:1,50:.5,51:1}
for i,v in scales.items(): s[i] = v
A = W['W'] * s[None,:] / s[:,None]
B = W['U'] / s[:,None]
d = W['b'] / s
O = W['V'] * s[None,:]
fsm = [0,1,3,8,9,11,12,15,19,21,28,29,31,41,49,50]
for i in range(52):
    if i in fsm or i in [2,6,7,10,17,20,22,25,27,32,33,38,39,40,42,43,46,47,51]:
        print(i, "b",d[i], "U", B[i].tolist(),
              "W",[(j,float(v)) for j,v in enumerate(A[i]) if v],
              "V", O[:,i].tolist())
np.savez('/work/canonical.npz', W=A,U=B,b=d,V=O,c=W['c'],scale=s,fsm=fsm)
print("Counter error bound:", 256 * 1e-8 * 77**3 / 3)

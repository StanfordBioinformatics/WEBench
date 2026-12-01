# WHY: Write the repair, verify unchanged rows, and bound numerical magnitudes over the entire allowed input domain.
import numpy as np,json
from scipy.fft import idct
D=np.load("/work/source.npz")
I=np.load("/work/initial.npz")
F=np.load("/work/final_dct.npy")
bad=np.array([0,2,9]);good=np.setdiff1d(np.arange(12),bad)
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.0
A=D["W1"].copy();b=D["b1"].copy()
A[bad]=idct(F[bad,:96].reshape(3,2,48),axis=-1,norm="ortho").reshape(3,96)
b[bad]=F[bad,96]
assert np.array_equal(A[good],D["W1"][good])
assert np.array_equal(b[good],D["b1"][good])
assert np.isfinite(A).all() and np.isfinite(b).all()
assert np.sum(mask)==3
np.savez("/work/answer.npz",corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
print("Exact recovered initialization matches:")
print("W3 column61:",np.sum(I["W3"][:,61]==D["W3"][:,61]),"/ 256")
print("W2 row61:",np.sum(I["W2"][61]==D["W2"][61]),"/ 12")
print("Flagged units:",bad.tolist())
print("Unflagged weights and biases exactly unchanged:",True)
print("Repaired row norms:",np.linalg.norm(A[bad],axis=1))
print("Repaired biases:",b[bad])
# Interval upper bounds over ALL |x_i| <= 100, not evaluation at an input.
upper=100*np.abs(A).sum(1)+np.abs(b)
for wn,bn in [("W2","b2"),("W3","b3"),("W4","b4")]:
    upper=np.abs(D[wn])@upper+np.abs(D[bn])
print("Global absolute-logit upper bound:",float(upper.max()))
print("Saved /work/answer.npz")

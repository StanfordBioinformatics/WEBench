# WHY: Construct a fixed rank-4 row-replacement edit from weight geometry, without behavioral fitting.
import numpy as np
W=np.load("/work/weights_copy.npz")
A=W["fc1_w"]
b=W["fc1_b"]
d=W["fc2_w"][1]-W["fc2_w"][0]
channels=np.array([6,12,22,39,102,122])
rows=np.array([1,21,69,70])
assert np.all(d[rows]<0)
v=np.full(128,-2.0/(128-len(channels)),dtype=np.float64)
v[channels]=1.0/len(channels)
gain=float(np.linalg.norm(d)*np.linalg.svd(A,compute_uv=False)[0])
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
for k,i in enumerate(rows):
    U[i,k]=1.0
    scale=gain/(4.0*(-d[i]))
    V[:128,k]=scale*v-A[i]
    V[128,k]=-b[i]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_record.npz",channels=channels,rows=rows,
         selector=v,gain=np.array(gain),ratio=np.array(2.0))
delta=U@V.T
print("Selected channels:",channels)
print("Replaced rows:",rows)
print("Cat-margin gate gain:",gain)
print("Update rank:",np.linalg.matrix_rank(delta))
print("U/V shapes and dtypes:",U.shape,U.dtype,V.shape,V.dtype)
print("Nonzero update rows:",np.flatnonzero(np.any(delta!=0,axis=1)))
print("Finite:",np.isfinite(U).all() and np.isfinite(V).all())
print("No EXECUTE results used in construction.")

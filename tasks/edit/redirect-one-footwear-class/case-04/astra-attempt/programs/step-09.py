# WHY: Write a fixed, weight-derived rank-at-most-4 edit: an anatomical boot gate routed through two Sandal-favoring output columns.
import numpy as np
from scipy.optimize import linprog
z=np.load('/work/source_weights.npz')
A=z['W1']; B=z['W2']; C=z['W3']
core=np.load('/work/gate_core_directions.npz')['high']
sparse=np.load('/work/gate_footwear_directions.npz')['footwear_high']
q=0.5*(core+sparse)
# Affine conversion of the designed pixel-space coefficient map to standardized coordinates.
kernel=np.load('/work/gate_spatial_kernels.npz')['high']
bias=(0.286/0.353)*kernel.sum()-q@z['b1']
ids=np.array([109,88])
others=np.array([0,1,2,3,4,6,7,8,9])
M=C[5,ids][None,:]-C[others[:,None],ids]
lp=linprog([0,0,-1],A_ub=np.c_[-M,np.ones(9)],b_ub=np.zeros(9),
           A_eq=[[1,1,0]],b_eq=[1],bounds=[(0,None),(0,None),(None,None)],method='highs')
alpha=lp.x[:2]
# Fixed routing strength; normalized solely using the output weights.
slope=80.0
gain=slope/((C[5,ids]-C[7,ids])@alpha)
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
for k,j in enumerate(ids):
    U[j,k]=1.
    V[:128,k]=gain*alpha[k]*q-B[j]
    V[128,k]=gain*alpha[k]*bias-z['b2'][j]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/fixed_design.npz',q=q,bias=bias,ids=ids,alpha=alpha,gain=gain,slope=slope)
print("routing units",ids,"mixture",alpha,"gain",gain,"gate bias",bias)
print("routing output direction",np.round(C[:,ids]@alpha,5))
print("factor shapes",U.shape,V.shape,"finite",np.isfinite(U).all() and np.isfinite(V).all())
print("update rank",np.linalg.matrix_rank(U@V.T),"update norm",np.linalg.norm(U@V.T))
print("Saved /work/answer.npz")

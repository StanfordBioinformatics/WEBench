# WHY: Derive an exact absolute-value/linear split of the first ReLU and a
# DC-preserving four-channel factorization of its linear contribution.
# Every objective below is computed from weight tensors only.
import numpy as np
from scipy.linalg import orth, null_space
S=np.load("/work/source_weights.npz")
F=np.load("/work/pool_fusion.npz")
B=S["w2"]
P=F["P4hat"]
d=S["head"][:,1]-S["head"][:,0]
scale=abs(d)
DC=S["w1"].sum((2,3))
affine_directions=np.column_stack([DC,S["b1"]])  # 8 x 4, derived solely from weights
response=B.sum((2,3))@affine_directions          # 12 x 4
Uw=orth(scale[:,None]*response)
print("required response rank",Uw.shape[1])
assert Uw.shape[1]==4
U=Uw/scale[:,None]
C=np.einsum("jo,oikm->jikm",Uw.T*scale[None,:],B)
print("linear DC/bias preservation error",
      np.max(abs(U@C.sum((2,3))@affine_directions-response)))

# Map each 3x3 filter on the eight first-stage channels to its composed RGB kernel.
L=np.zeros((3*10*10,8*3*3))
for i in range(8):
    for y in range(3):
        for x in range(3):
            kernel=np.zeros((3,10,10))
            kernel[:,2*y:2*y+6,2*x:2*x+6]=P[i]
            L[:,i*9+y*3+x]=kernel.reshape(-1)

# Final stride adds offsets (0,4) in original-image coordinates.
def shifted_columns(Q):
    out=np.zeros((4,3*14*14,Q.shape[-1]))
    for s,(dy,dx) in enumerate([(0,0),(0,4),(4,0),(4,4)]):
        z=np.zeros((3,14,14,Q.shape[-1]))
        z[:,dy:dy+10,dx:dx+10,:]=Q.reshape(3,10,10,-1)
        out[s]=z.reshape(3*14*14,-1)
    return out

reference=np.zeros((12,3,14,14))
reference[:,:,4:,4:]=F["reference_kernel"]
reference=reference.reshape(12,-1)
D=np.zeros((12,4,4));D[:,:,3]=U
Cflat=C.reshape(4,72)
fixed_stats=Cflat@np.repeat(affine_directions,9,axis=0)
Nc=null_space(np.repeat(affine_directions,9,axis=0).T)
# Each 2x2 factor has fixed sum U[o,j], preserving all four affine directions.
sum_matrix=np.zeros((4,16))
for j in range(4):sum_matrix[j,4*j:4*j+4]=1
Nd=null_space(sum_matrix)
np.savez("/work/linear_split_initial.npz",
         C=Cflat,D=D,U=U,L=L,reference=reference,
         Nc=Nc,Nd=Nd,scale=scale,affine_directions=affine_directions,
         response=response,fixed_stats=fixed_stats,
         shifted_LN=shifted_columns(L@Nc))
initial=np.einsum("ojs,srj->or",D,shifted_columns(L@Cflat.T))
print("initial composed linear-branch weighted relative error",
      np.linalg.norm((initial-reference)*scale[:,None])/np.linalg.norm(reference*scale[:,None]))

# Two-tap interpolation preserves each axis's DC and first moment.
J=np.array([[1.,.5,0.],[0.,.5,1.]])
Babs=np.einsum("ay,oiyx,bx->oiab",J,B,J)
print("absolute-branch DC error",np.max(abs(Babs.sum((2,3))-B.sum((2,3)))))
np.save("/work/absolute_branch_kernel.npy",Babs)

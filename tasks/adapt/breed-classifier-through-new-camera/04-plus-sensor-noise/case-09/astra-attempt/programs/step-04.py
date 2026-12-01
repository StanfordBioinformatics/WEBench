# WHY: Compute boundary-aware Gram matrices of linear convolution operators,
# then solve a constrained weight-tensor matching problem. No images or network
# activations are created or evaluated.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.linalg import solve
z=np.load("/work/source_arrays.npz")
o=np.load("/work/operator_design.npz")
P=o["P"]; C=o["C"]; T=o["T"]; N=o["N"]; d=o["d"]; K=o["K"]
n=P.shape[0]
r=np.fft.ifft2(P).real
axis=np.arange(64)
dy=(axis[:,None]-axis[None,:])%n
# Axes are (image_y, image_x, second_y, second_x).
R=r[dy[:,None,:,None],dy[None,:,None,:]]
Rb=convolve1d(R,z["cam_blur"],axis=0,mode="mirror")
Rb=convolve1d(Rb,z["cam_blur"],axis=1,mode="mirror")
Rbb=convolve1d(Rb,z["cam_blur"],axis=2,mode="mirror")
Rbb=convolve1d(Rbb,z["cam_blur"],axis=3,mode="mirror")
coords=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
centers=np.array([(i,j) for i in range(0,64,2) for j in range(0,64,2)])
loc=centers[:,None,:]+coords[None,:,:]
mask=np.all((loc>=0)&(loc<64),axis=2)
loc=np.clip(loc,0,63)
ind=64*loc[:,:,0]+loc[:,:,1]
pairmask=mask[:,:,None]*mask[:,None,:]
def average_patch(M):
    M=M.reshape(4096,4096)
    return (M[ind[:,:,None],ind[:,None,:]]*pairmask).mean(axis=0)
Sx=average_patch(R)
Sbx=average_patch(Rb)
Sbb=average_patch(Rbb)
coverage=mask.mean(axis=0)
Sn=np.diag(coverage)
# Residual from the affine response offset varies only at padded positions.
mcenter=mask.astype(float)-coverage
Goff=np.kron(np.outer(d,d),mcenter.T@mcenter/len(mask))
Gx=np.kron(C,Sx)
Gy=np.kron(T@C@T.T,Sbb)+np.kron(N,Sn)+Goff
Gyx=np.kron(T@C,Sbx)
E=np.kron(np.eye(3),np.ones((1,15)))
target=z["conv1_w"].sum(axis=(2,3))@np.linalg.inv(T)
GE=solve(Gy,E.T,assume_a="pos")
small=E@GE
HD=(GE@solve(small,target.T,assume_a="pos")).T
Hu=solve(Gy,Gyx@K.T,assume_a="pos")
H=(Hu+GE@solve(small,target.T-E@Hu,assume_a="pos")).T
HA=H-HD
orig=np.einsum("oi,ij,oj->o",K,Gx,K)
out=np.einsum("oi,ij,oj->o",H,Gy,H)
cross=np.einsum("oi,ij,oj->o",H,Gyx,K)
base=np.einsum("oi,ij,oj->o",HD,Gy,HD)
ac=np.einsum("oi,ij,oj->o",HA,Gy,HA)
alpha=np.sqrt(np.maximum(orig-base,0)/ac)
print("coverage:",coverage.reshape(3,5))
print("Per-filter metrics: relative residual, norm ratio, DC-preserving norm-restoration factor")
for i in range(32):
    print(i,round(np.sqrt(max(0,out[i]+orig[i]-2*cross[i])/orig[i]),3),
          round(np.sqrt(out[i]/orig[i]),3), round(alpha[i],3))
print("Orthogonality error:",np.max(np.abs(np.einsum("oi,ij,oj->o",HD,Gy,HA))))
print("Relative difference from interior inverse:",np.linalg.norm(H-o["H"])/np.linalg.norm(o["H"]))
np.savez("/work/boundary_design.npz",H=H,HD=HD,HA=HA,alpha=alpha,
         Gx=Gx,Gy=Gy,Gyx=Gyx,orig=orig,out=out,cross=cross,
         coverage=coverage,T=T,d=d,C=C,N=N,P=P)

# WHY: Estimate a normalization-scale covariance from quadratic products of weights only.
# No image, network output, or hidden activation is computed.
import numpy as np
from scipy.optimize import nnls
d = np.load("/work/source_arrays.npz")
w = d["conv1_w"].reshape(32,3,15)
S = w.sum(axis=2)
Xmean = np.column_stack((-S,np.ones(32)))
theta = np.linalg.lstsq(Xmean,d["conv1_b"],rcond=None)[0]
# Model: RGB covariance B shared across a patch, plus RGB covariance D local to pixels.
pairs = [(i,j) for i in range(3) for j in range(i,3)]
Q0 = np.column_stack([S[:,i]*S[:,j]*(1 if i==j else 2) for i,j in pairs])
Q1 = np.column_stack([(w[:,i,:]*w[:,j,:]).sum(1)*(1 if i==j else 2) for i,j in pairs])
Q = np.column_stack((Q0,Q1))
v = np.linalg.lstsq(Q,np.ones(32),rcond=None)[0]
def unpack(a):
    M=np.zeros((3,3))
    for z,(i,j) in zip(a,pairs):
        M[i,j]=M[j,i]=z
    return M
B,D=unpack(v[:6]),unpack(v[6:])
print("shared covariance",B)
print("local covariance",D)
print("eigenvalues",np.linalg.eigvalsh(B),np.linalg.eigvalsh(D))
print("pixel covariance",B+D)
print("quadratic normalization residual rms",np.sqrt(np.mean((Q@v-1)**2)))

# Independent PSD model using fixed colour/spatial covariance bases.
colors = np.array([[1,1,1],[1,0,0],[0,1,0],[0,0,1],[1,-1,0],[1,1,-2]],float)
colors /= np.linalg.norm(colors,axis=1,keepdims=True)
coords=np.array([(i,j) for i in range(3) for j in range(5)])
dist=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
kernels=[np.ones((15,15)),np.exp(-dist/2),np.exp(-dist/.7),np.eye(15)]
bases=[]
for K in kernels:
    for c in colors:
        z=np.einsum("c,ocp->op",c,w)
        bases.append(np.einsum("op,pq,oq->o",z,K,z))
Qpsd=np.column_stack(bases)
coef,_=nnls(Qpsd,np.ones(32))
Cp=np.zeros((3,3))
for j,a in enumerate(coef):
    c=colors[j%len(colors)]
    Cp+=a*np.outer(c,c)
print("PSD pixel covariance",Cp)
print("PSD normalization residual rms",np.sqrt(np.mean((Qpsd@coef-1)**2)))
A=float(d["cam_gain"][0])*d["cam_mix"]
print("mixed standardized means",A@theta[:3])
print("mixed standardized std, shared/local model",np.sqrt(np.diag(A@(B+D)@A.T)))
print("mixed standardized std, PSD model",np.sqrt(np.diag(A@Cp@A.T)))
np.savez("/work/weight_moments.npz",mean=theta[:3],covariance=Cp,
         alternative_covariance=B+D)

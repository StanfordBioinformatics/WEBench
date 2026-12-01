# WHY: Construct a first-layer camera inverse by tensor algebra using analytic camera moments
# and a fixed smoothness metric. No network forward pass or sampled image is used.
import numpy as np
from scipy.special import binom, factorial
from scipy.signal import convolve2d
from scipy.linalg import solve

z=np.load("/work/source_arrays.npz")
names=[k for k in z.files if not k.startswith("cam_")]
A=z["cam_gain"][0]*z["cam_mix"]
gamma=z["cam_gamma"]
blur=z["cam_blur"]
K=z["conv1_w"].reshape(32,-1)
b=z["conv1_b"]

# Fixed, data-free metric: standardized RGB variance .85, colour correlation .90,
# and an exponential spatial covariance of length 8 pixels.
variance=.85
colour_correlation=.90
length=8.
Cc=variance*((1-colour_correlation)*np.eye(3)+colour_correlation*np.ones((3,3)))
noisevar=16*(z["cam_noise"][0]**2+.5*z["cam_noise"][1]**2)
B=np.outer(blur,blur)
BB=convolve2d(B,B,mode="full")
off=np.arange(-5,6)
by,bx=np.meshgrid(off,off,indexing="ij")
off2=np.arange(-10,11)
bby,bbx=np.meshgrid(off2,off2,indexing="ij")

positions=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
d=positions[:,None,:]-positions[None,:,:]
def covsp(dh,dw):
    return np.exp(-np.hypot(dh,dw)/length)
S=covsp(d[:,:,0],d[:,:,1])
SB=np.sum(B[None,None,:,:]*covsp(
    d[:,:,0,None,None]+by, d[:,:,1,None,None]+bx),axis=(-1,-2))
SBB=np.sum(BB[None,None,:,:]*covsp(
    d[:,:,0,None,None]+bby,d[:,:,1,None,None]+bbx),axis=(-1,-2))
Csource=np.kron(Cc,S)
Craw=np.kron(A@Cc@A.T,SBB)+noisevar*np.eye(45)
rawvar=np.diag(Craw).reshape(3,15)[:,0]

# Sixth-order Taylor polynomial of the exact standardized response:
# t = 2*((1+z/2)**gamma - 1).
degree=6
coef=np.zeros((3,degree+1))
for n in range(1,degree+1):
    coef[:,n]=2**(1-n)*binom(gamma,n)

# Convert polynomial to Hermite coefficients with these analytic variances.
# This supplies a positive-semidefinite metric for the camera response residual.
H=np.zeros_like(coef)
for k in range(degree+1):
    for m in range((degree-k)//2+1):
        n=k+2*m
        H[:,k] += (coef[:,n]*factorial(n)/
                    (factorial(k)*2**m*factorial(m))*rawvar**m)
mean_camera=H[:,0]
Q=np.zeros((45,45))
for k in range(1,degree+1):
    hk=np.repeat(H[:,k],15)
    Q += factorial(k)*(hk[:,None]*hk[None,:])*(Craw**k)
P=np.kron(H[:,1,None]*(A@Cc),SB)  # camera/source cross-operator
G=solve(Q, P@K.T, assume_a="pos").T

# Restore each filter's metric norm, avoiding the contrast loss of a shrinkage inverse.
target_energy=np.einsum("oi,ij,oj->o",K,Csource,K)
inverse_energy=np.einsum("oi,ij,oj->o",G,Q,G)
scale=np.sqrt(target_energy/inverse_energy)
G*=scale[:,None]
newb=b-G.reshape(32,3,15).sum(2)@mean_camera

answer={k:np.array(z[k],dtype=np.float64) for k in names}
answer["conv1_w"]=G.reshape(32,3,3,5)
answer["conv1_b"]=newb
np.savez("/work/candidate_moment.npz",**answer)
np.savez("/work/inverse_analysis.npz",
    A=A,Cc=Cc,S=S,SB=SB,SBB=SBB,Csource=Csource,Craw=Craw,
    Q=Q,P=P,H=H,mean_camera=mean_camera,scale=scale,
    target_energy=target_energy,inverse_energy=inverse_energy)
print("Fixed metric parameters:",variance,colour_correlation,length)
print("Standardized raw sensor-noise variance:",noisevar)
print("Raw-camera variances:",rawvar)
print("Analytic camera response offsets:",mean_camera)
print("Analytic linear response coefficients:",H[:,1])
print("Q eigenvalue range:",np.linalg.eigvalsh(Q)[[0,-1]])
print("Filter norm restoration factors:",np.round(scale,3))
print("Compensated first-layer weights min/max:",G.min(),G.max())
print("Compensated first-layer biases min/max:",newb.min(),newb.max())
print("Tensor-space correlation estimates:",
      np.round(1/scale,3))
print("Saved /work/candidate_moment.npz")

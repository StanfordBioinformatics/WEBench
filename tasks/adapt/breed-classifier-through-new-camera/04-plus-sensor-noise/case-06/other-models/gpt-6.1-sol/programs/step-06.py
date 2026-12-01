# WHY: Build the final analytic first-layer inverse around the colour center inferred
# solely from the supplied DC weights and biases. No network or image is evaluated.
import numpy as np
from scipy.special import binom, factorial
from scipy.linalg import solve

z=np.load("/work/source_arrays.npz")
a=np.load("/work/inverse_analysis.npz")
mean=np.load("/work/bias_dc_analysis.npz")["mean_x"]
A=a["A"]
Cc=a["Cc"]
S,SB,SBB=a["S"],a["SB"],a["SBB"]
Csource=a["Csource"]
K=z["conv1_w"].reshape(32,45)
Kdc=z["conv1_w"].sum((2,3))
gamma=z["cam_gamma"]
rawmean=A@mean
u_mean=.5+.25*rawmean
noisevar=16*(z["cam_noise"][0]**2+z["cam_noise"][1]**2*u_mean)
Craw=np.kron(A@Cc@A.T,SBB)+np.diag(np.repeat(noisevar,15))
rawvar=np.diag(Craw).reshape(3,15)[:,0]

degree=6
coef=np.zeros((3,degree+1))
base=1+rawmean/2
coef[:,0]=2*(base**gamma-1)
for n in range(1,degree+1):
    coef[:,n]=2**(1-n)*binom(gamma,n)*base**(gamma-n)
H=np.zeros_like(coef)
for k in range(degree+1):
    for m in range((degree-k)//2+1):
        n=k+2*m
        H[:,k] += (coef[:,n]*factorial(n)/
                    (factorial(k)*2**m*factorial(m))*rawvar**m)

Q=np.zeros((45,45))
for k in range(1,degree+1):
    hk=np.repeat(H[:,k],15)
    Q += factorial(k)*np.outer(hk,hk)*Craw**k
P=np.kron(H[:,1,None]*(A@Cc),SB)
G=solve(Q,P@K.T,assume_a="pos").T
target_norm2=np.einsum("oi,ij,oj->o",K,Csource,K)
inverse_norm2=np.einsum("oi,ij,oj->o",G,Q,G)
scale=np.sqrt(target_norm2/inverse_norm2)
G*=scale[:,None]
newb=z["conv1_b"]+Kdc@mean-G.reshape(32,3,15).sum(2)@H[:,0]

names=[k for k in z.files if not k.startswith("cam_")]
answer={k:np.array(z[k],dtype=np.float64) for k in names}
answer["conv1_w"]=G.reshape(32,3,3,5)
answer["conv1_b"]=newb
assert len(answer)==17
assert all(v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=1e6
           for v in answer.values())
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_inverse_analysis.npz",
         mean=mean,rawmean=rawmean,H=H,Q=Q,P=P,Craw=Craw,
         scale=scale,target_norm2=target_norm2,inverse_norm2=inverse_norm2)

# Algebraic identity-camera limit: the same unregularized matrix construction
# must return the original filter tensor, without evaluating any inputs.
identity_G=solve(Csource,Csource@K.T,assume_a="pos").T
print("Identity-operator tensor error:",np.max(np.abs(identity_G-K)))
print("Weight-derived RGB center:",.5+.25*mean)
print("Mean raw camera u:",u_mean)
print("Analytic centered response coefficients:",H[:,1])
print("Analytic camera offsets:",H[:,0])
print("Q eigenvalue endpoints:",np.linalg.eigvalsh(Q)[[0,-1]])
print("Norm restoration factor range:",scale.min(),scale.max())
print("Final conv1 weight range:",G.min(),G.max())
print("Final conv1 bias range:",newb.min(),newb.max())
print("Changed arrays:",[k for k in names if not np.array_equal(answer[k],z[k])])
print("Saved /work/answer.npz")

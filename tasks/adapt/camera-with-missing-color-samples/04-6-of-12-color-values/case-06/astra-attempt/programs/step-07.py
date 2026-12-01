# WHY: Build the analytic camera-adapted network and prepare algebraic verification inputs.
# The verification inputs are not training data; no network is evaluated here.
import numpy as np
S=dict(np.load("/work/source_arrays.npz"))
E=dict(np.load("/work/camera_inverse.npz"))
Sigma=np.load("/work/full_covariance_diagnostic.npz")["Sigma_full"]
V=S["conv1_w"].reshape(96,12)
mu=np.linalg.lstsq(V,S["bn1_mean"],rcond=None)[0]
M=E["M"]
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
Ma=M[active]
R=np.zeros((12,12))
R[:,active]=np.linalg.solve(Ma@Sigma@Ma.T,Ma@Sigma).T
d=2*(M@np.ones(12)-np.ones(12))
Vnew=V@R
c=V@mu-Vnew@(M@mu+d)
answer={k:np.array(v,dtype=np.float64,copy=True)
        for k,v in S.items() if k!="cam_resp"}
answer["conv1_w"]=Vnew.reshape(96,3,2,2)
answer["bn1_mean"]=S["bn1_mean"]-c
np.savez("/work/answer.npz",**answer)

post=Sigma-R@M@Sigma
post=(post+post.T)/2
total=np.einsum("oi,ij,oj->o",V,Sigma,V)
missing=np.einsum("oi,ij,oj->o",V,post,V)
print("full mean-equation RMS",np.sqrt(np.mean((V@mu-S["bn1_mean"])**2)))
print("standardized patch mean",mu.reshape(3,2,2))
print("reconstruction error RMS in pixel units",np.sqrt(np.trace(post)/12)/4)
print("BN-normalized retained variance",
      1-np.sum(S["bn1_g"]**2*missing/(S["bn1_var"]+1e-5))/
        np.sum(S["bn1_g"]**2*total/(S["bn1_var"]+1e-5)))
print("conv1 maximum magnitude",np.abs(Vnew).max())
print("bn1_mean maximum magnitude",np.abs(answer["bn1_mean"]).max())
print("arrays",len(answer))
print("unchanged arrays",[k for k in answer if np.array_equal(answer[k],S[k])])

# Inputs in the exactly recoverable affine subspace mu + range(Sigma M^T).
Q=np.linalg.qr(Sigma@Ma.T)[0]
ii,jj=np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
coeff=np.stack([0.35*np.sin((m+1)*ii/13+(m+2)*jj/17) for m in range(6)])
patch0=np.broadcast_to(mu[:,None,None],(12,32,32)).copy()
patch1=patch0+np.einsum("ik,khw->ihw",Q,coeff)
def assemble(patch):
    return patch.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
inputs=[]
for patch in [patch0,patch1]:
    inputs.append(assemble(patch))
    inputs.append(assemble(np.einsum("ij,jhw->ihw",M,patch)+d[:,None,None]))
inputs=np.asarray(inputs,dtype=np.float64)
np.save("/work/algebra_verification_inputs.npy",inputs)
np.savez("/work/final_design.npz",Sigma=Sigma,mu=mu,M=M,R=R,d=d,post=post)
print("verification input range",inputs.min(),inputs.max())
print("recoverable-subspace matrix residual",np.max(np.abs(R@M@Q-Q)))

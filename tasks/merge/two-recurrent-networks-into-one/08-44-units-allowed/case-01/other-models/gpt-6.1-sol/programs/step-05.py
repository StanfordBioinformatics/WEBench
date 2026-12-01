# WHY: Construct a shared linear realization from weights and inspect its balanced-truncation spectrum.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, svd
D=np.load("/work/sources.npz"); L=np.load("/work/linear_analysis.npz")
np.set_printoptions(precision=9,suppress=True,linewidth=170)
M=block_diag(L["A_M"],L["B_M"])
K=np.concatenate([L["A_K"],L["B_K"]],axis=0)
d=np.concatenate([L["A_d"],L["B_d"]])
C=np.concatenate([L["A_C"],L["B_C"]],axis=0)
U,s,_=svd(C,full_matrices=False)
print("joint controllability singular values:",s)
U=U[:,:16]
Ar=U.T@M@U; Br=U.T@K; dr=U.T@d
print("joint invariant residual",np.linalg.norm(M@U-U@Ar))
print("input residual",np.linalg.norm(K-U@Br),"bias residual",np.linalg.norm(d-U@dr))
print("shared eig:",np.sort_complex(np.linalg.eigvals(Ar)))
Oout=[]; Ogates=[]
for i,p in enumerate(["A","B"]):
    ids=L[p+"_L"]; nids=L[p+"_N"]; Up=U[i*48:(i+1)*48]
    wh=D[p+"_W_hh"].reshape(3,64,64)
    Oout.append(D[p+"_V"][:,ids]@Up)
    Ogates.append(wh[:,nids][:,:,ids].reshape(48,48)@Up)
Oout=np.concatenate(Oout,axis=0)
Ogates=np.concatenate(Ogates,axis=0)
print("output map singular values",svd(Oout,compute_uv=False))
print("gate map singular values",svd(Ogates,compute_uv=False))
# Analytic stationary covariance of the public input law.
# Segmented channels have E[x^2]=65/192 and their long-run hold probability is 27/28.
varcontrol=65/192
aval=np.arange(16,65)/64
varrandom=np.mean(aval*(aval+1/64)/3)
pulse_amp=np.arange(32,65)/64
varpulse=np.mean(pulse_amp**2)*(.08)
cov=np.diag([varcontrol]*3+[varrandom]*3+[varpulse,.75*varpulse])
cov[6,7]=cov[7,6]=.25*varpulse
print("input covariance",cov)
evals,evecs=np.linalg.eigh(cov)
Bc=Br@(evecs*np.sqrt(evals))
def balance(B,C,label):
    P=solve_discrete_lyapunov(Ar,B@B.T)
    Q=solve_discrete_lyapunov(Ar.T,C.T@C)
    ep,up=np.linalg.eigh((P+P.T)/2)
    eq,uq=np.linalg.eigh((Q+Q.T)/2)
    Rp=up*np.sqrt(np.maximum(ep,0))
    Rq=uq*np.sqrt(np.maximum(eq,0))
    hu,h,ht=svd(Rq.T@Rp)
    R=Rp@ht.T@np.diag(1/np.sqrt(h))
    S=np.diag(1/np.sqrt(h))@hu.T@Rq.T
    print(label, "Hankel singulars:",h)
    return R,S,h
save=dict(U=U,A=Ar,B=Br,d=dr,Oout=Oout,Ogates=Ogates,input_cov=cov)
for name,CO in [("out",Oout),("gates",Ogates),("both",np.concatenate([Oout,Ogates]))]:
    R,S,h=balance(np.concatenate([Bc,dr[:,None]],axis=1),CO,name)
    save[name+"_R"]=R;save[name+"_S"]=S;save[name+"_h"]=h
np.savez("/work/shared_analysis.npz",**save)
# Test whether nonlinear input rows have any exact cross-source sharing.
a=D["A_W_ih"].reshape(3,64,8)[:,L["A_N"]].transpose(1,0,2).reshape(16,-1)
b=D["B_W_ih"].reshape(3,64,8)[:,L["B_N"]].transpose(1,0,2).reshape(16,-1)
dist=np.linalg.norm(a[:,None]-b[None],axis=2)
print("minimum cross-source nonlinear input distance",dist.min())

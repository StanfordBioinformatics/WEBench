# WHY: Derive an affine sensor correction analytically from posterior moments and compare sensor-reconstruction risks, not network behavior.
import numpy as np
s=np.load("/work/source_arrays.npz"); d=np.load("/work/moment_model.npz")
qs=np.load("/work/sensor_posterior.npz")["samples"]
order=d["order"]; C=d["C"]; mu=d["mu"]
N=len(qs); ii=np.arange(6)*2; jj=ii+1
EA=np.zeros((12,12));ET=np.zeros((12,12)); EC=np.zeros((12,12))
Em=np.zeros(12); Emm=np.zeros((12,12)); Eoff=np.zeros(12)
for q in np.array_split(qs,56):
    A=np.zeros((len(q),12,12));T=np.zeros_like(A)
    c=np.cos(q[:,:6]);sn=np.sin(q[:,:6]);g=np.exp(q[:,6:12])
    A[:,ii,ii]=g*c;A[:,jj,jj]=g*c;A[:,ii,jj]=-g*sn;A[:,jj,ii]=g*sn
    T[:,ii,ii]=c/g;T[:,jj,jj]=c/g;T[:,ii,jj]=sn/g;T[:,jj,ii]=-sn/g
    mn=np.einsum("bij,j->bi",A,mu)+q[:,12:]
    EA+=A.sum(0);ET+=T.sum(0)
    EC+=(A@C@A.transpose(0,2,1)).sum(0)
    Em+=mn.sum(0);Emm+=mn.T@mn
    Eoff+=np.einsum("bij,bj->bi",T,q[:,12:]).sum(0)
EA/=N;ET/=N;EC/=N;Em/=N;Emm/=N;Eoff/=N
Vmean=Emm-np.outer(Em,Em)
Vx=EC+Vmean
# Reorder to original physical coordinates.
def original_matrix(M):
    r=np.empty_like(M);r[np.ix_(order,order)]=M;return r
def original_vector(v):
    r=np.empty_like(v);r[order]=v;return r
C0=original_matrix(C); EA0=original_matrix(EA)
Vx0=original_matrix(Vx); m0=original_vector(Em)
P=s["P"]
Kzx=P@C0@EA0.T
B=np.linalg.solve(Vx0,Kzx.T).T
R=np.eye(12)-B@Kzx.T
R=(R+R.T)/2
# Posterior-mean inverse map, for a sensor-estimation comparison.
T0=original_matrix(ET); off0=original_vector(Eoff)
Binv=P@T0; cinv=-P@(off0+s["mu"])
def risk(BB,cc):
    bias=BB@m0+cc
    return np.trace(np.eye(12)-BB@Kzx.T-Kzx@BB.T+BB@Vx0@BB.T)+bias@bias
print("posterior predictive new-sensor mean",m0)
print("conditional residual eigenvalues",np.linalg.eigvalsh(R))
print("affine minimum-MSE normalized risk",np.trace(R))
print("mean-inverse normalized risk",risk(Binv,cinv))
uncert=np.diag(s["W1"]@R@s["W1"].T)
print("first-layer linear-form uncertainty variances",uncert)
print("candidate Gaussian tanh attenuation range",
      np.min(1/np.sqrt(1+np.pi/2*uncert)),np.max(1/np.sqrt(1+np.pi/2*uncert)))
np.savez("/work/affine_correction.npz",mu=m0,P=B,R=R,
         EA=EA0,Vx=Vx0,Vmean=original_matrix(Vmean),Binv=Binv,cinv=cinv)

# WHY: Write the analytically compensated network, using camera physics and weight-space operators only.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm, ndtr
from scipy.stats import beta
from scipy.linalg import eigh
D=np.load("/work/source_arrays.npz")
B=np.load("/work/boundary_operators.npz")
K=D["conv1_w"].reshape(32,45)
mu=B["mu"]; valid=B["valid"]; vm=B["vm"]
L=np.ones((3,3))/3; Q=np.eye(3)-L
ops=B["ops"]
A=D["cam_gain"][0]*D["cam_mix"]
gamma=D["cam_gamma"]; n0,n1=D["cam_noise"]
Cb0=B["diag_maps"][0].mean()*L+B["diag_maps"][1].mean()*Q
muz=A@mu
umean=.5+.25*muz
uvar=np.diag(A@Cb0@A.T)/16
rows=A.sum(axis=1); lower=.5-.5*rows
bm=(umean-lower)/rows; bv=uvar/rows**2
conc=bm*(1-bm)/bv-1
ba=bm*conc; bb=(1-bm)*conc
eh,wh=roots_hermitenorm(32); wh/=np.sqrt(2*np.pi)
ysmean=[]; slopes=[]; noisevar=[]
for c in range(3):
    t,w=roots_jacobi(160,bb[c]-1,ba[c]-1)
    w/=w.sum()
    u=lower[c]+rows[c]*(t+1)/2
    nv=n0*n0+n1*n1*u
    noisy=np.clip(u[:,None]+np.sqrt(nv[:,None])*eh,0,1)
    yy=2*((2*noisy)**gamma[c]-1)
    cond=yy@wh
    m=w@cond
    a=(w@((4*(u-.5)-muz[c])*(cond-m)))/(16*uvar[c])
    ysmean.append(m); slopes.append(a)
    noisevar.append(w@((yy*yy)@wh-cond**2))
ysmean=np.array(ysmean); slopes=np.array(slopes); noisevar=np.array(noisevar)
hg,hw=roots_hermitenorm(128); hw/=np.sqrt(2*np.pi)
prob=np.clip(ndtr(hg),1e-14,1-1e-14)
res=[]
for c in range(3):
    u=lower[c]+rows[c]*beta.ppf(prob,ba[c],bb[c])
    noisy=np.clip(u[:,None]+np.sqrt((n0*n0+n1*n1*u)[:,None])*eh,0,1)
    ey=(2*((2*noisy)**gamma[c]-1))@wh
    res.append(ey-ysmean[c]-slopes[c]*(4*(u-.5)-muz[c]))
res=np.array(res)
Rcurve=(res*hw)@res.T
J=np.diag(slopes)@A
def matrix(T):
    return T.transpose(2,0,3,1).reshape(45,45)
Cxx=ops[0,0,:,:,None,None]*L+ops[1,0,:,:,None,None]*Q
Cxb=ops[0,1,:,:,None,None]*L+ops[1,1,:,:,None,None]*Q
Cbb=ops[0,2,:,:,None,None]*L+ops[1,2,:,:,None,None]*Q
Sx=matrix(Cxx)+B["mean_cov"]
Sxy=matrix(np.einsum("ijcd,ed->ijce",Cxb,J)
           +vm[:,:,None,None]*np.outer(mu,ysmean))
Cyy=np.einsum("ac,ijcd,bd->ijab",J,Cbb,J)
curve_spatial=B["curve_samples"]/B["diag_maps"][0].mean()**2
Cyy+=curve_spatial[:,:,None,None]*Rcurve
Cyy+=np.diag(valid)[:,:,None,None]*np.diag(noisevar)
Cyy+=vm[:,:,None,None]*np.outer(ysmean,ysmean)
Sy=matrix(Cyy)
K0=np.linalg.solve(Sy,(K@Sxy).T).T
S=K@Sx@K.T; M=K0@Sy@K0.T
def power(H,p):
    d,u=eigh((H+H.T)/2)
    d=np.maximum(d,1e-12*d.max())
    return (u*d**p)@u.T
uncertainty=float(B["uncertainty"])
diag=np.diag(np.diag(S))
Mreg=M+uncertainty*diag
Sreg=S+uncertainty*diag
mh=power(Mreg,.5); mi=power(Mreg,-.5)
R=mi@power(mh@Sreg@mh,.5)@mi
Knew=R@K0
Knew*=np.sqrt(np.diag(S)/np.diag(Knew@Sy@Knew.T))[:,None]
dc_old=np.einsum("oci,i->oc",K.reshape(32,3,15),valid)
dc_new=np.einsum("oci,i->oc",Knew.reshape(32,3,15),valid)
bnew=D["conv1_b"]+dc_old@mu-dc_new@ysmean
names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={name:np.array(D[name],dtype=np.float64) for name in names}
answer["conv1_w"]=Knew.reshape(32,3,3,5)
answer["conv1_b"]=bnew.astype(np.float64)
assert len(answer)==17
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
           for a in answer.values())
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_statistics.npz",
         Sx=Sx,Sxy=Sxy,Sy=Sy,S=S,M=M,J=J,R=R,
         mu=mu,ysmean=ysmean,noisevar=noisevar,Rcurve=Rcurve)
print("Saved /work/answer.npz")
print("Response slopes:",slopes)
print("Camera means:",ysmean)
print("Retained kernel-norm ratios before scale correction:",
      np.sqrt(np.diag(M)/np.diag(S)))
print("First-layer weight range:",Knew.min(),Knew.max())
print("First-layer bias range:",bnew.min(),bnew.max())
print("Unchanged arrays:",[n for n in names if np.array_equal(answer[n],D[n])])
print("Total parameters:",sum(a.size for a in answer.values()))

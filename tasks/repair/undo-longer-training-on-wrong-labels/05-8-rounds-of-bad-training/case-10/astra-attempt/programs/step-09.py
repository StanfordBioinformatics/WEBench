# WHY: Measure the six fine-class parameter directions after excluding coarse task directions and the channel-common direction.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]
E=np.load("/work/decomposition.npz"); F=E["F"]
Templates=np.load("/work/template_geometry.npz")
Aw=A[:,:128]; Bw=B[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10]); una=np.array([2,3,8,10])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:11]
co=(Bw[P]-Bw[P].mean(0))@Aw@Q
N=null_space(co)
Qf=Q@N
Df=F@Bw@Aw@Qf
u,s,v=np.linalg.svd(Df,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("fine feature subspace shape",Qf.shape)
print("fine head singulars",s)
print("trunk singulars in fine subspace",np.linalg.svd(Qf.T@C,compute_uv=False))
print("fine label singular directions (rows=breeds)\n",F.T@u)
T=Templates["soft"]
Tfine=F@T@Qf
print("fine template singulars",np.linalg.svd(Tfine,compute_uv=False))
print("head-template fine cosine",np.sum(Tfine*Df)/np.linalg.norm(Tfine)/np.linalg.norm(Df))
print("per-group fine cosines",
      np.sum(Tfine[:3]*Df[:3])/np.linalg.norm(Tfine[:3])/np.linalg.norm(Df[:3]),
      np.sum(Tfine[3:]*Df[3:])/np.linalg.norm(Tfine[3:])/np.linalg.norm(Df[3:]))
print("head/template fine cross-mode diagonal",np.diag(u.T@Tfine@v.T))
# Output common suppression estimated outside this fixed, healthy-trunk-aligned signal subspace.
Qh=np.linalg.qr(Aw@Q,mode="reduced")[0]
q=Bw[P].mean(0)-Bw[M].mean(0)
qr=q-Qh@(Qh.T@q)
coef=((Bw[P]@qr).mean()-Bw[M]@qr)/(qr@qr)
print("drift direction norm and signs",np.linalg.norm(qr),np.sum(qr<0))
print("missing correction coefficients",coef)
Bcorr=B.copy()
Bcorr[M,:128]+=coef[:,None]*qr
print("corrected missing means",Bcorr[M,:128].mean(1))
print("corrected row norms",np.linalg.norm(Bcorr[:,:128],axis=1))
print("fine corrected weight bias",F@Bcorr[:,-1])
print("fine corrected row mean",F@Bcorr[:,:128].mean(1))
# Ratios of head/trunk parameter strength on unaffected contrast directions.
Du=(Bw[una]-Bw[una].mean(0))@Aw@Q
Uc,Sc,Vc=np.linalg.svd(Du,full_matrices=False)
Qc=Q@Vc[:3].T
print("unaffected contrast singulars",Sc[:3])
print("trunk norms on unaffected singular dirs",np.linalg.norm(Qc.T@C,axis=1))
print("head/trunk ratios",Sc[:3]/np.linalg.norm(Qc.T@C,axis=1))
np.savez("/work/fine_geometry.npz",Q=Q,Qf=Qf,Df=Df,F=F,qr=qr,Bcorr=Bcorr)

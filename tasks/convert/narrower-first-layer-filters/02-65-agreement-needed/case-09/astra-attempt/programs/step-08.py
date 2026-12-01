# WHY: Build a moment-separated, covariance-normalized kernel reduction using only spatial matrices and supplied filters.
import numpy as np
from scipy.linalg import null_space
A=np.load("/work/projection_design.npz"); F=np.load("/work/prior_fit.npz"); LD=np.load("/work/luma_design.npz")
S=A["spatial"]; ix=A["sel"]; T=S[np.ix_(ix,ix)]; pos=F["positions"]
wb=LD["source_basis"]; Cb=LD["color_basis"]
Ms=np.column_stack([np.ones(15),pos])
Mt=np.column_stack([np.ones(9),pos[ix]])
def orthobasis(V,M):
    U=np.linalg.solve(V,M)
    Q=[]
    for i in range(M.shape[1]):
        k=U[:,i].copy()
        for q in Q: k-=q*(q@V@k)
        k/=np.sqrt(k@V@k)
        Q.append(k)
    return np.stack(Q,axis=1)
Qs=orthobasis(S,Ms); Qt=orthobasis(T,Mt)
coef=wb[:,0]@S@Qs
srcres=wb[:,0]-coef@Qs.T
tcoef=coef.copy()
tcoef[:,0]=wb[:,0].sum(axis=1)/(Qt[:,0].sum())
poly=tcoef@Qt.T
pred=srcres@A["projection"].T
pred-=(pred@T@Qt)@Qt.T
L=np.linalg.cholesky(T)
N=null_space((L.T@Qt).T)
b0=pred@L@N
Kres=srcres@S@srcres.T
ev,U=np.linalg.eigh((Kres+Kres.T)/2)
idx=np.argsort(ev)[::-1][:6]
E=U[:,idx]*np.sqrt(np.maximum(ev[idx],0))
u,s,vt=np.linalg.svd(E.T@b0,full_matrices=False)
fullres=E@(u@vt)@N.T@np.linalg.inv(L)
er=np.diag(Kres)
def normres(h):
    return h*np.sqrt(np.maximum(er,0)/np.maximum(np.einsum("oi,ij,oj->o",h,T,h),1e-30))[:,None]
pred=normres(pred); fullres=normres(fullres)
ed_src=coef[:,0]**2; ed_tar=tcoef[:,0]**2
es=np.einsum("oi,ij,oj->o",wb[:,0],S,wb[:,0])
gain=np.sqrt(np.maximum(es-ed_tar,0)/np.maximum(es-ed_src,1e-30))
dc=tcoef[:,[0]]@Qt[:,[0]].T
def gg(v,Z):
    return np.einsum("oai,ab,ij,pbj->op",v,Cb,Z,v)
K=gg(wb,S); sd=np.sqrt(np.diag(K)); R=K/sd[:,None]/sd[None,:]
print("Source luminance texture-residual fraction:")
print(np.round(er/es,3))
print("Texture Gram eigenvalues:",np.round(ev[-12:],5))
for mix in [0,.25,.5,.75,1]:
    res=normres((1-mix)*pred+mix*fullres)
    lum=dc+gain[:,None]*(poly-dc+res)
    v=LD["base"].copy();v[:,0]=lum
    d=-wb.copy();d[:,:,ix]+=v
    error=np.diag(gg(d,S))/sd**2
    diff=gg(v,T)/sd[:,None]/sd[None,:]-R
    moment=lum@pos[ix]*np.sqrt(3)
    print("moment-separated Gram fraction",mix,
          "mean error",round(error.mean(),4),
          "Gram discrepancy /32",round(np.sum(diff*diff)/32,4),
          "filter30 error",round(error[30],4),
          "filter30 moments",np.round(moment[30],3),
          "filter30 raw norm",round(np.linalg.norm(v[30]),3))
print("Gradient moment conversion, source to target (rows y,x):")
print(np.round((Qs[:,1:].T@Ms[:,1:]),3))
print(np.round((Qt[:,1:].T@Mt[:,1:]),3))
print("Moment-separated target filter30 at half Gram correction:")
res=normres(.5*pred+.5*fullres)
lum=dc+gain[:,None]*(poly-dc+res)
print(np.round(lum[30].reshape(3,3)*np.sqrt(3),3))
np.savez("/work/moment_design.npz",pred_res=pred,full_res=fullres,res_energy=er,
         dc=dc,poly=poly,gain=gain,spatial=S,sel=ix,source_basis=wb,basis=F["basis"],
         base=LD["base"],color_basis=Cb)

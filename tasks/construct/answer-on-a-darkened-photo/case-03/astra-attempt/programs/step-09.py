# WHY: Refine normalization constants and the input filter metric using only supplied weight/bias equations.
import numpy as np
from scipy.optimize import lsq_linear, least_squares, brentq
from scipy.special import ndtr
z=np.load("/work/source_weights.npz")
old=np.load("/work/input_geometry.npz")
cent={}
for layer in range(2,7):
    dc=z[f"conv{layer}_w"].sum((2,3)); b=z[f"conv{layer}_b"]
    if layer==4:
        d=np.zeros((96,96))
        for g in range(4): d[24*g:24*g+24,24*g:24*g+24]=dc[24*g:24*g+24]
        dc=d
    scalar,offset=np.linalg.lstsq(np.column_stack([-dc.sum(1),np.ones(len(b))]),b,rcond=None)[0]
    lam=.3 if layer==5 else .5
    m=lsq_linear(np.vstack([dc,np.sqrt(lam)*np.eye(dc.shape[1])]),
                 np.r_[-b+offset,np.full(dc.shape[1],np.sqrt(lam)*scalar)],
                 bounds=(.1*scalar,2*scalar),tol=1e-11).x
    cent[f"m{layer-1}"]=m; cent[f"beta{layer}"]=b+dc@m
    print("center",layer-1,np.round([m.min(),np.median(m),m.max()],4),
          "bias-equation residual",round(float(np.std(b+dc@m)),4))
np.savez("/work/weight_centers.npz",**cent)
mu=old["mu"]; beta=old["beta1"]; w=z["conv1_w"].reshape(32,-1)
sig=[]
for m,b in zip(cent["m1"],beta):
    sig.append(brentq(lambda s:s*np.exp(-.5*(b/s)**2)/np.sqrt(2*np.pi)+b*ndtr(b/s)-m,1e-5,20))
sig=np.array(sig)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
L=np.ones((3,3))/3; H=np.eye(3)-L
C0=1.40107*L+.0045*H; C1=1.45819*L+.05111*H
tri=np.tril_indices(3)
def pack(C):
    M=np.linalg.cholesky(C)
    v=M[tri].copy()
    v[[0,2,5]]=np.log(v[[0,2,5]])
    return v
def unpack(v):
    v=v.copy(); v[[0,2,5]]=np.exp(v[[0,2,5]])
    M=np.zeros((3,3)); M[tri]=v
    return M@M.T
init=np.r_[pack(C0),pack(C1),np.log(12.)]
def residual(v):
    A=unpack(v[:6]); B=unpack(v[6:12]); ell=np.exp(v[12])
    C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
    ratios=np.einsum("ni,ij,nj->n",w,C,w)/sig**2
    return np.r_[ratios-1,
                 .12*(A-C0).ravel(),.12*(B-C1).ravel(),
                 .15*(np.diag(A+B)-np.diag(C0+C1)),.04*(v[12]-np.log(12.))]
res=least_squares(residual,init,max_nfev=400,ftol=1e-10,xtol=1e-10,gtol=1e-10)
A=unpack(res.x[:6]); B=unpack(res.x[6:12]); ell=np.exp(res.x[12])
C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
ratios=np.einsum("ni,ij,nj->n",w,C,w)/sig**2
print("spatial length",round(float(ell),3),"pixel covariance",np.round(A+B,4))
print("normalization ratios",np.round(np.quantile(ratios,[0,.25,.5,.75,1]),4))
np.savez("/work/input_geometry.npz",mu=mu,beta1=beta,sigma1=sig,covariance=C,
         color_global=A,color_local=B,spatial_length=ell,
         coef=old["coef"],lengths=old["lengths"])
# Update the stationary metric implementation to use the refined PSD color matrices.
p="/work/construct.py"; s=open(p).read()
start=s.index("    C=np.zeros_like(dist)\n",s.index("def photo_cov"))
end=s.index("\ndef conv1_patch_gram",start)
s=s[:start]+'''    if "color_global" in GEO:
        ca=A[:,0].astype(int); cb=B[:,0].astype(int)
        return GEO["color_global"][ca[:,None],cb[None,:]]+GEO["color_local"][ca[:,None],cb[None,:]]*np.exp(-dist/float(GEO["spatial_length"]))
    C=np.zeros_like(dist)
    for j,ell in enumerate(GEO["lengths"]):
        R=np.exp(-dist/ell)
        C+=R*(GEO["coef"][2*j]/3+GEO["coef"][2*j+1]*(same-1/3))
    return C
''' + s[end:]
open(p,"w").write(s)

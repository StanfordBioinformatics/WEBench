# WHY: Inspect and optionally restore the Gram structure of compressed filters using weights only.
import numpy as np
from scipy.linalg import block_diag, null_space
z=np.load("/work/source_weights.npz")
geo=np.load("/work/compression_geometry.npz")
a=geo["a"]; v=geo["v"]; vn=geo["vn"]; K=geo["K"]; ix=geo["inside"]
Q=np.load("/work/colour_basis.npy")
Ks=block_diag(*K); Ki=block_diag(*[k[np.ix_(ix,ix)] for k in K])
Kis=block_diag(*[k[ix,:] for k in K])
A=a.reshape(32,45); V=v.reshape(32,27); VN=vn.reshape(32,27)
Gs=A@Ks@A.T; Gn=VN@Ki@VN.T
sd=np.sqrt(np.diag(Gs))
corrs=Gs/np.outer(sd,sd); corrn=Gn/np.outer(sd,sd)
errs=np.abs(corrn-corrs); np.fill_diagonal(errs,0)
pairs=sorted([(errs[i,j],i,j) for i in range(32) for j in range(i)],reverse=True)
print("Largest normalized Gram changes (pair, source, compressed):")
for _,i,j in pairs[:16]:
    print((i,j),round(corrs[i,j],4),round(corrn[i,j],4))
ev,U=np.linalg.eigh(Ki)
sqrtK=(U*np.sqrt(ev))@U.T
invK=(U/np.sqrt(ev))@U.T
D=np.zeros((27,3))
for c in range(3): D[9*c:9*(c+1),c]=1
B=invK@D
P=null_space(B.T) # 27 x 24 orthonormal zero-DC coefficient directions.
dc=a.sum(axis=2)
Tmin=dc@np.linalg.solve(B.T@B,B.T)
Gmin=Tmin@Tmin.T
R=Gs-Gmin
er,Ur=np.linalg.eigh(R)
order=np.argsort(er)[::-1]
er=er[order]; Ur=Ur[:,order]
print("Residual Gram eigenvalues:",np.round(er,5))
F=Ur[:,:24]*np.sqrt(np.maximum(er[:24],0))
M=A@Kis.T@invK
u,s,vt=np.linalg.svd(F.T@M@P,full_matrices=False)
T=Tmin+F@(u@vt)@P.T
VG=T@invK
Gg=VG@Ki@VG.T
print("Relative Gram error joint correction:",np.linalg.norm(Gg-Gs)/np.linalg.norm(Gs))
cross=np.diag(VG@Kis@A.T)
print("Joint filter cosines:",np.round(cross/np.sqrt(np.diag(Gg)*np.diag(Gs)),4))
print("RGB coefficient max |.| projection/norm/joint:",
      np.max(np.abs(V)),np.max(np.abs(VN)),np.max(np.abs(VG)))
print("Total weighted coefficient errors, projection/norm/joint:")
for B0 in [V,VN,VG]:
    err=Gs+B0@Ki@B0.T-A@Kis.T@B0.T-B0@Kis@A.T
    print(np.trace(err), np.linalg.norm(err), np.sqrt(np.maximum(np.diag(err),0)).mean())
print("Joint DC max error:",np.max(np.abs(VG@D-dc)))
wg=np.einsum("kc,okuv->ocuv",Q,VG.reshape(32,3,3,3))
np.savez("/work/gram_preserved.npz",conv1_w=wg.astype(np.float64),conv1_b=z["conv1_b"])
np.save("/work/gram_colour_weights.npy",VG.reshape(32,3,9))

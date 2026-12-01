# WHY: Shrink conv1 by a weight-space projection and analytically compose an affine darkening approximation.
import numpy as np
z=np.load("/work/source_weights.npz"); geo=np.load("/work/input_geometry.npz")
C=geo["covariance"]; mu=geo["mu"]
coords=[(c,y,x) for c in range(3) for y in range(-1,2) for x in range(-2,3)]
inside=np.array([i for i,(c,y,x) in enumerate(coords) if -1<=x<=1])
Csmall=C[np.ix_(inside,inside)]
P=C[:,inside]@np.linalg.inv(Csmall+1e-7*np.eye(27))
wc=z["conv1_w"].reshape(32,-1)@P
dc=z["conv1_w"].sum((2,3))
# The affine coefficients follow directly from expanding the specified quadratic
# around the bias-derived channel centers, retaining its constant variance term.
var=np.diag(C).reshape(3,15)[:,0]
slope=1+.5*mu
shift=-1+.25*(var-mu*mu)
# Center-preserving spatial projection, then affine input composition.
bc=z["conv1_b"]+(dc-wc.reshape(32,3,3,3).sum((2,3)))@mu
wt=wc.reshape(32,3,3,3)*slope[None,:,None,None]
bt=bc+wc.reshape(32,3,3,3).sum((2,3))@shift
a=wt.reshape(32,-1)
centered_bias=bt+a@np.repeat(mu,9)
G=a@Csmall@a.T+np.outer(centered_bias,centered_bias)
norm=np.sqrt(np.diag(G)); cos=G/np.outer(norm,norm)
np.fill_diagonal(cos,-1)
eig=np.linalg.eigvalsh(G)[::-1]; e=np.cumsum(eig)/sum(eig)
print("darkening slope/shift:",np.round(slope,4),np.round(shift,4))
print("filter nearest affine cosine",np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
print("affine metric retained energy",[(r,round(float(e[r-1]),3)) for r in [4,8,12,16,24]])
print("spatial weight error fraction",round(float(np.trace(z["conv1_w"].reshape(32,-1)@C@z["conv1_w"].reshape(32,-1).T-wc@Csmall@wc.T)/np.trace(z["conv1_w"].reshape(32,-1)@C@z["conv1_w"].reshape(32,-1).T)),4))
np.savez("/work/first_projection.npz",w=wt,b=bt,cov=Csmall,mu=mu,
         centered_bias=centered_bias,source_projected=wc,source_projected_b=bc)

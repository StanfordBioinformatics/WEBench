# WHY: Numerically integrate the specified scalar camera response and derive an analytic linear inverse; no network or image examples are used.
import numpy as np
from scipy.special import ive, roots_jacobi
z=np.load("/work/source_weights.npz")
sp=np.load("/work/spatial_operators.npz")
w=z["conv1_w"]; dc=w.sum((2,3))
coef=np.linalg.lstsq(np.c_[-dc,np.ones(32)],z["conv1_b"],rcond=None)[0]
mu=coef[:3]
fit=np.load("/work/spectral_weight_diagnostics.npy")[1]
cut=fit[0]; vl,vc=np.exp(fit[1:3]); al,ac=fit[3:5]
B=sp["B"]; ts=sp["ts"]; N=64
d=abs(np.arange(N)[:,None]-np.arange(N)[None,:])
def blurred_variance(alpha):
    q=np.exp(alpha*np.log(ts)-cut**2*ts)*ive(0,2*ts)**2
    q/=q.sum()
    ans=0.
    for t,q0 in zip(ts,q):
        if q0<1e-14: continue
        R=ive(d,2*t)/ive(0,2*t)
        ans+=q0*np.mean(np.diag(B@R@B.T))**2
    return ans
fl=blurred_variance(al); fc=blurred_variance(ac)
P=np.eye(3)-np.ones((3,3))/3
C=vl*fl*np.ones((3,3))+vc*fc*P
M=z["cam_gain"][0]*z["cam_mix"]; gamma=z["cam_gamma"]
m=M@mu; V=M@C@M.T
row=M.sum(1)
nu=[]; slope=[]; residual=[]
for c in range(3):
    lo,hi=-2*row[c],2*row[c]
    eta=(m[c]-lo)/(hi-lo)
    concentration=(m[c]-lo)*(hi-m[c])/V[c,c]-1
    aa=eta*concentration; bb=(1-eta)*concentration
    x,q=roots_jacobi(128,bb-1,aa-1); q/=q.sum()
    t=lo+(hi-lo)*(x+1)/2
    response=2*((1+t/2)**gamma[c]-1)
    mean=q@response
    j=(q@((t-m[c])*response))/V[c,c]
    nv=q@((response-mean-j*(t-m[c]))**2)
    nu.append(mean); slope.append(j); residual.append(nv)
    print("channel",c,"beta parameters",aa,bb,
          "mean response",mean,"effective slope",j,"curvature variance",nv)
nu=np.array(nu); slope=np.array(slope); residual=np.array(residual)
D=np.diag(np.sqrt(residual)/np.diag(V))
Rcurv=D@(V*V)@D
A=slope[:,None]*M
T=C@A.T@np.linalg.inv(A@C@A.T+Rcurv)
print("source mean",mu,"blur covariance\n",C)
print("blur variance fractions",fl,fc)
print("camera-only affine inverse:\n",T,"\noffset:",mu-T@nu)
print("effective linear colour transfer:\n",T@A)
print("curvature correlation:\n",Rcurv/np.sqrt(residual[:,None]*residual[None,:]))
np.savez("/work/camera_linear_design.npz",mu=mu,nu=nu,slope=slope,
         residual=residual,V=V,vl=vl,vc=vc,al=al,ac=ac,cut=cut,T=T,
         C=C,colour_offset=mu-T@nu)

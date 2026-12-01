# WHY: Recover an input-centering parameter from conv1 weights and analytically approximate the camera's scalar response.
import numpy as np
from scipy.special import betaln
from numpy.polynomial.legendre import leggauss
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]; b=S["conv1_b"]
fy=np.array([31/32,1,1.])
fx=np.array([31/32,31/32,1,1,31/32])
dc=np.einsum("oihw,h,w->oi",w,fy,fx)
rn=np.linalg.norm(w.reshape(32,-1),axis=1)
A=dc/rn[:,None]; y=-b/rn
mu=np.linalg.solve(A.T@A+.02*np.eye(3),A.T@y)
print("Input-centering factor:",mu)
print("relative bias residual:",np.linalg.norm(b+dc@mu)/np.linalg.norm(b))
p0=np.clip((mu+2)/4,.2,.8)
mix=S["cam_mix"]; gain=float(S["cam_gain"][0]); gamma=S["cam_gamma"]
t,wt=leggauss(384); t=(t+1)/2; wt=wt/2
m=mix@p0
aa=[]; dd=[]; eqs=[]
for c in range(3):
    alpha=3*m[c]; beta=3*(1-m[c])
    prob=wt*np.exp((alpha-1)*np.log(t)+(beta-1)*np.log1p(-t)-betaln(alpha,beta))
    prob/=prob.sum()
    q=np.minimum(gain*t,1)**gamma[c]
    et=prob@t; eq=prob@q
    slope=(prob@(t*q)-et*eq)/(prob@(q*q)-eq*eq)
    aa.append(slope); dd.append(et-slope*eq); eqs.append(eq)
aa=np.array(aa); dd=np.array(dd); eqs=np.array(eqs)
inverse=mix.__class__ if False else np.linalg.inv(mix)@np.diag(aa)
offset=np.linalg.inv(mix)@(2*aa+4*dd)-2
print("Original RGB centering:",p0)
print("Camera RGB centering:",eqs)
print("Inverse-response slopes:",aa)
print("Standardised affine inverse matrix:\n",inverse)
print("Standardised affine inverse offset:",offset)
print("inverse mix condition number",np.linalg.cond(mix))
np.savez("/work/camera_affine.npz",photo_mu=mu,camera_mu=4*eqs-2,
         inverse=inverse,offset=offset,slopes=aa)

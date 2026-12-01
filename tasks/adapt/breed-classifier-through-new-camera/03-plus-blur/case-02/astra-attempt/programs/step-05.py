# WHY: Approximate the camera response analytically and inspect tensor-derived spectral norms; no images or networks are run.
import numpy as np
d=np.load("/work/source_arrays.npz")
p=np.load("/work/spatial_projection.npz")
r=float(d["cam_gain"][0])*d["cam_mix"].sum(1)
gamma=d["cam_gamma"]

# Closed-form moments of s^q on [1-r,1+r] with density
# 3/(4r) * (1-((s-1)/r)^2). This is a fixed central weighting
# for approximation of the camera equation, not a supplied/generated image set.
def moment(q,r):
    def J(t):
        return ((1+r)**(t+1)-(1-r)**(t+1))/(t+1)
    return 3/(4*r)*((1-1/r**2)*J(q)+2/r**2*J(q+1)-J(q+2)/r**2)

a=[]; b=[]
for rc,gc in zip(r,gamma):
    m=moment(gc,rc)
    slope=(moment(gc+1,rc)-m)/(moment(2*gc,rc)-m*m)
    offset=2*slope*(1-m)
    a.append(slope); b.append(offset)
a=np.array(a); b=np.array(b)
A=float(d["cam_gain"][0])*d["cam_mix"]
L=np.linalg.solve(A,np.diag(a))
offset=np.linalg.solve(A,b)
print("inverse response slopes:",a)
print("inverse response offsets:",b)
print("combined colour inverse:\n",L)
print("combined standardized-input offset:",offset)
print("source per-filter spectral norms:",np.round(np.sqrt(p["target"]),3))
print("projected per-filter spectral norms:",np.round(np.sqrt(p["effective"]),3))

# Inspect DC/AC spectral energy algebraically.
G=p["G"]; one=np.ones(15)
v=np.linalg.solve(G,one); v/=v.sum()
K=p["Kp"].reshape(32,3,15)
K0=K.sum(2)[:,:,None]*v
R=p["R"]
energy0=np.einsum("aci,cd,adj,ij->a",K0,R,K0,G)
print("minimum DC fraction of target energy:",np.round(energy0/p["target"],3))
print("AC-only spectral-norm restoring factors:",
      np.round(np.sqrt(np.maximum(p["target"]-energy0,0)/
                       np.maximum(p["effective"]-energy0,1e-15)),3))
np.savez("/work/colour_compensation.npz",L=L,offset=offset,a=a,b=b)

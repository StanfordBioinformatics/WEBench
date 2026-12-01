# WHY: Construct constrained kernel projections and measure weight-space errors and energy preservation only.
import numpy as np
D=np.load("/work/source_weights.npz")
F=np.load("/work/prior_fit.npz")
w=D["conv1_w"].reshape(32,3,15)
S=F["spatial"]; mask=F["mask"]; B=F["basis"]
C=B.T@F["color"]@B
sel=F["sel"]
T=S[np.ix_(sel,sel)]
P=np.linalg.solve(T,S[sel,:])
q=np.linalg.solve(T,np.ones(9)); q/=q.sum()
u=np.einsum("oci,ji->ocj",w,P)
sums=w.sum(axis=2)
dc=sums[:,:,None]*q[None,None,:]
hp=u-u.sum(axis=2)[:,:,None]*q[None,None,:]
con=dc+hp
def energy(v,S):
    return np.einsum("oci,cd,ij,odj->o",v,C,S,v)
es=energy(w,S); ed=energy(dc,T); eh=energy(hp,T)
gain=np.sqrt(np.maximum(es-ed,0)/np.maximum(eh,1e-20))
# If the minimum energy under exact DC preservation exceeds the source energy,
# use that minimum; otherwise the positive root is the closest equal-energy solution.
normed=dc+gain[:,None,None]*hp
def error(v):
    err=-w.copy()
    err[:,:,sel]+=v
    return energy(err,S)
print("Minimum-energy unit-sum spatial pattern:")
print(np.round(q.reshape(3,3),4))
print("filter: retained unconstrained energy; DC energy/source; DC-constrained gain; RMS error/source")
for i in range(32):
    print(i,*(round(float(x),4) for x in
          [energy(u,T)[i]/es[i],ed[i]/es[i],gain[i],
           np.sqrt(error(u)[i]/es[i]),np.sqrt(error(normed)[i]/es[i])]))
print("normed kernel squared-energy/source min,max",
      (energy(normed,T)/es).min(),(energy(normed,T)/es).max())
print("max per-RGB sum error",abs(normed.sum(axis=2)-sums).max())
print("Selected channel-summed target filters:")
for i in [0,8,10,14,18,22,30,31]:
    print(i, np.round(normed[i].sum(axis=0).reshape(3,3),3))
np.savez("/work/projection_design.npz",spatial=S,color=C,sel=sel,projection=P,q=q,
         original=w,least_squares=u,dc_constrained=con,energy_matched=normed,gain=gain)

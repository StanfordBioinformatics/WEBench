# WHY: Construct analytic 3x3 candidates by constrained kernel projection and
# zero-DC spectral-energy restoration. All quantities are computed from weights.
import numpy as np
S=np.load("/work/source_weights.npz")
D=np.load("/work/metric_diagnostics.npz")
j=np.flatnonzero((D["sigma"]==.3)&(D["extra"]==.5))[0]
Cs=D["covariances"][j]
lam=D["colour_scales"][j]
Q=D["Q"]
coords=D["coords"]
inner=np.flatnonzero(abs(coords[:,1])<=1)
w=S["conv1_w"]
v=np.einsum("ac,ocuv->oauv",Q,w).reshape(32,3,15)
one=np.ones(9)
target=np.empty((32,3,9))
base=np.empty_like(target)
for a in range(3):
    C=Cs[a]
    A=C[np.ix_(inner,inner)]
    P=np.linalg.solve(A,C[inner])
    u=np.linalg.solve(A,one)
    P+=u[:,None]*(1-P.sum(axis=0))[None,:]/u.sum()
    target[:,a]=v[:,a]@P.T
    base[:,a]=v[:,a].sum(axis=1)[:,None]*(u/u.sum())[None,:]
    print("Mode",a,"outer-middle projection:\n",P[:,5].reshape(3,3))
As=Cs[:,inner][:,:,inner]
ac=target-base
def energy(t,C):
    return np.einsum("oai,aij,oaj,a->o",t,C,t,lam)
src_energy=energy(v,Cs)
base_energy=energy(base,As)
ac_energy=energy(ac,As)
projected_energy=energy(target,As)
g=np.sqrt(np.maximum(src_energy-base_energy,0)/np.maximum(ac_energy,1e-15))
# Do not remove detail when exact energy restoration is incompatible with DC preservation.
g=np.maximum(1,g)
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("Metric parameters:",D["parameters"][j],"colour scales",lam)
print("Source energies:",src_energy)
print("Projected energies:",projected_energy)
print("Zero-DC restoration gains:",g)
for strength,name in [(0.,"projection"),(.5,"half_restore"),(1.,"restore")]:
    gain=1+strength*(g-1)
    t=base+gain[:,None,None]*ac
    out=np.einsum("ac,oauv->ocuv",Q,t.reshape(32,3,3,3))
    np.savez("/work/"+name+".npz",conv1_w=out.astype(np.float64),
             conv1_b=S["conv1_b"].astype(np.float64))
    emb=np.zeros_like(v);emb[:,:,inner]=t
    err=energy(emb-v,Cs)
    print(name,"mean relative metric error",np.mean(err/src_energy),
          "max DC difference",np.max(abs(out.sum((2,3))-w.sum((2,3)))),
          "relative metric norm range",np.sqrt(energy(t,As)/src_energy).min(),
          np.sqrt(energy(t,As)/src_energy).max())
np.savez("/work/projection_design.npz",covariances=Cs,colour_scales=lam,
         Q=Q,coords=coords,inner=inner,base=base,projected=target,gains=g)

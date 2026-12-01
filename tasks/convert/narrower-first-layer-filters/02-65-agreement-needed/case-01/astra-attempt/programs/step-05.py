# WHY: Construct a DC- and spectral-energy-preserving 3x3 layer entirely from the supplied weights.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].astype(np.float64)
b=D["conv1_b"].astype(np.float64)
coords=np.array([(r,c) for r in range(-1,2) for c in range(-2,3)])
sel=np.flatnonzero(np.abs(coords[:,1])<=1)
delta=coords[:,None,:]-coords[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
ps=(r2+(2*np.pi/64)**2)**(-2.9/2)*np.exp(-0.25**2*r2)
cv=np.fft.ifft2(ps).real
cv/=cv[0,0]
K=cv[delta[:,:,0]%N,delta[:,:,1]%N]
T=K[np.ix_(sel,sel)]
P=np.linalg.solve(T,K[sel,:])
u=np.linalg.solve(T,np.ones(9))
u/=u.sum()
P+=u[:,None]*(1-P.sum(axis=0))[None,:]
src=w.reshape(32,3,15)
projected=np.einsum("ts,ocs->oct",P,src)
dc=src.sum(axis=2)
minimum=dc[:,:,None]*u[None,None,:]
free=projected-minimum
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
colour=np.array([1.,.068,.018])
def energy(a,cov):
    ac=np.einsum("kc,ocp->okp",Q,a)
    return np.einsum("oki,ij,okj,k->o",ac,cov,ac,colour)
es=energy(src,K)
em=energy(minimum,T)
ef=energy(free,T)
print("minimum-DC / source energy:",np.round(em/es,4))
assert np.all(es>em), "Exact energy matching is infeasible under the DC constraint."
gain=np.sqrt((es-em)/ef)
target=minimum+gain[:,None,None]*free
print("zero-DC gains:",np.round(gain,4))
print("maximum DC discrepancy:",np.max(np.abs(target.sum(axis=2)-dc)))
print("maximum relative energy discrepancy:",np.max(np.abs(energy(target,T)/es-1)))
print("left-omitted-pixel projection:\n",np.round(P[:,5].reshape(3,3),4))
print("right-omitted-pixel projection:\n",np.round(P[:,9].reshape(3,3),4))
down=np.sum(D["conv2_w"]**2,axis=(0,2,3))
for label,a in [("crop",src[:,:,sel]),("DC projection",projected),("energy-preserving projection",target)]:
    embedded=np.zeros_like(src)
    embedded[:,:,sel]=a
    er=energy(embedded-src,K)
    et=energy(embedded,K)
    cross=(es+et-er)/2
    corr=cross/np.sqrt(es*et)
    print(label,
          "weighted relative squared kernel error",float(np.sum(down*er)/np.sum(down*es)),
          "correlation min/median/mean",np.round([corr.min(),np.median(corr),corr.mean()],4))
    if label=="energy-preserving projection":
        print("per-filter spectral correlations:",np.round(corr,4))
np.savez("/work/answer.npz",conv1_w=target.reshape(32,3,3,3),conv1_b=b)
np.savez("/work/projection_design.npz",K=K,P=P,colour_basis=Q,colour_eigenvalues=colour,
         gain=gain,source_energy=es,target_energy=energy(target,T))
print("Saved /work/answer.npz; maximum weight magnitude:",np.max(np.abs(target)))

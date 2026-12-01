# WHY: Compare weight-tensor approximation errors in a fixed spatial smoothness
# metric. These are kernel quadratic forms, not network evaluations.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
coords=np.array([(y,x) for y in [-1,0,1] for x in range(-2,3)],float)
mid=np.arange(5,10)
scales=np.array([.5,1.,2.,4.,8.,16.,32.])
r2=np.sum((coords[:,None,:]-coords[None,:,:])**2,axis=-1)
C=np.mean(np.exp(-r2[:,:,None]/(2*scales**2)),axis=2)
Q=C[np.ix_(mid,mid)]
P=np.linalg.solve(Q,C[mid,:])
# Enforce exact per-colour DC preservation for the full 3x5 kernel.
v=np.linalg.solve(Q,np.ones(5))
P+=v[:,None]*(1-P.sum(axis=0))[None,:]/v.sum()
A=np.zeros((5,15))
for k in range(15):
    A[k%5,k]=1
RGB=.9*np.ones((3,3))+.1*np.eye(3)
flat=w.reshape(32,3,15)
sumw=flat@A.T
proj=flat@P.T
def norm2(a,spatial):
    return np.einsum("oci,cd,ij,odj->o",a,RGB,spatial,a)
N=norm2(flat,C)
Ns=norm2(sumw,Q)
Np=norm2(proj,Q)
embed=np.zeros((15,5)); embed[mid,np.arange(5)]=1
es=norm2(flat-sumw@embed.T,C)
ep=norm2(flat-proj@embed.T,C)
print("Off-row projection (each column maps one original tap):")
print(np.round(P[:,:5],4))
print("central-row projection:")
print(np.round(P[:,5:10],4))
print("channel: sum/source norm, projection/source norm, relative errors sum & projection")
for i in range(32):
    print(i,np.round([np.sqrt(Ns[i]/N[i]),np.sqrt(Np[i]/N[i]),
                      np.sqrt(es[i]/N[i]),np.sqrt(ep[i]/N[i])],4))
print("Total squared norms and errors:",*[round(float(x),5) for x in
    [N.sum(),Ns.sum(),Np.sum(),es.sum(),ep.sum()]])
print("DC preservation max error:",np.max(np.abs(proj.sum(axis=2)-flat.sum(axis=2))))
np.savez("/work/kernel_metric.npz",C=C,Q=Q,P=P,RGB=RGB,coords=coords)

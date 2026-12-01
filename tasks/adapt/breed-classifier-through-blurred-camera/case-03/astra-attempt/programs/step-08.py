# WHY: Restore first-layer spectral filter norms analytically, without changing constant responses or using network behavior.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
fm=np.load("/work/first_metric.npz")
tm=np.load("/work/two_layer_metric.npz")
U=fm["U"]
w=np.einsum("ac,ocij->oaij",U,d["conv1_w"]).reshape(32,3,15)
v=d["conv2_w"].reshape(64,32,15)
G,C,T=[fm[n] for n in ["Gs","Cs","Ts"]]
base=np.empty_like(w);direction=np.empty_like(w)
for c in range(3):
    a=solve(G[c],np.ones(15),assume_a="pos")
    base[:,c]=w[:,c].sum(1)[:,None]*a[None,:]/a.sum()
    z=solve(G[c],C[c]@w[:,c].T,assume_a="pos").T
    direction[:,c]=z-z.sum(1)[:,None]*a[None,:]/a.sum()
target=np.einsum("ica,cab,icb->i",w,T,w)
base_energy=np.einsum("ica,cab,icb->i",base,G,base)
dir_energy=np.einsum("ica,cab,icb->i",direction,G,direction)
gain=np.sqrt(np.maximum(target-base_energy,0)/dir_energy)
z=base+gain[:,None,None]*direction
energy=np.einsum("ica,cab,icb->i",z,G,z)
print("Contrast-component gain restoration factors:",np.round(gain,3))
print("Maximum constant-response error:",np.max(abs(z.sum(2)-w.sum(2))))
print("Maximum relative norm error:",np.max(abs(energy/target-1)))
Gt,Ct,Tt=[tm[n] for n in ["G","C","T"]]
Gi=np.einsum("ica,cstab,icb->ist",z,Gt,z,optimize=True)
Ci=np.einsum("ica,cstab,icb->ist",z,Ct,w,optimize=True)
Ti=np.einsum("ica,cstab,icb->ist",w,Tt,w,optimize=True)
vp=np.empty_like(v)
for i in range(32):
    D=np.diag(np.diag(Ti[i]))
    A=Gi[i]+.2*D
    q=solve(A,(Ci[i]+.2*D)@v[:,i].T,assume_a="pos")
    t=solve(A,np.ones(15),assume_a="pos")
    q+=t[:,None]*(v[:,i].sum(1)-q.sum(0))[None,:]/t.sum()
    vp[:,i]=q.T
def first_error(a):
    return (np.einsum("ica,cab,icb->",a,G,a)-2*np.einsum("ica,cab,icb->",a,C,w)+target.sum())/target.sum()
def second_error(a):
    e=np.einsum("ois,ist,oit->",a,Gi,a)-2*np.einsum("ois,ist,oit->",a,Ci,v)
    t=np.einsum("ois,ist,oit->",v,Ti,v)
    return (e+t)/t
print("First-layer relative squared operator error:",first_error(z))
print("Second-layer path relative squared error, unchanged/corrected:",second_error(v),second_error(vp))
print("Second-layer relative coefficient change:",np.linalg.norm(vp-v)/np.linalg.norm(v))
ans={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
ans["conv1_w"]=np.einsum("ac,oaij->ocij",U,z.reshape(32,3,3,5))
ans["conv2_w"]=vp.reshape(64,32,5,3)
np.savez("/work/norm_preserved.npz",**ans)
np.savez("/work/norm_preserved_design.npz",w=z,v=vp,base=base,direction=direction,gain=gain)

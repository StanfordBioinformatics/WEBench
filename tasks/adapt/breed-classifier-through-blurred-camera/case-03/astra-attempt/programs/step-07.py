# WHY: Compare analytic first/second-layer inverse allocations solely by coefficient-space operator errors.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
b=np.load("/work/projection_basis.npz")
m=np.load("/work/two_layer_metric.npz")
fm=np.load("/work/first_metric.npz")
U=b["U"]
w=np.einsum("ac,ocij->oaij",U,d["conv1_w"]).reshape(32,3,15)
v=d["conv2_w"].reshape(64,32,15)
T,C,G=[m[n] for n in ["T","C","G"]]
P=m["P"]
Fg,Fc,Ft=[fm[n] for n in ["Gs","Cs","Ts"]]
be=b["beta"]; bb=be[:,None]*be[None,:]
HH,VV=b["HH"],b["VV"]
omega=np.pi*np.arange(64)/63
variance=np.dot(d["cam_blur"],np.arange(-5,6)**2)
def gram(s):
    return np.einsum("abf,cdg,fg->acbd",HH,VV,s,optimize=True).reshape(15,15)
def constrained(A,R,targets):
    z=solve(A,R,assume_a="pos")
    t=solve(A,np.ones(15),assume_a="pos")
    return z+t[:,None]*(targets-z.sum(0))[None,:]/t.sum()
Ti=np.einsum("ica,cstab,icb->ist",w,T,w,optimize=True)
source2=np.einsum("ois,ist,oit->",v,Ti,v)
importance=np.sum(v*v,axis=(0,2))
source1=np.einsum("i,ica,cab,icb->",importance,w,Ft,w)
ridge=.2
records=[]
allw=[]; allv=[]
for gh in [0.,.25,.5,.75,1.]:
    for gw in [0.,.25,.5,.75,1.]:
        R=np.exp(-variance/2*(gh*omega[:,None]**2+gw*omega[None,:]**2))
        z=np.empty_like(w)
        for c in range(3):
            cross=gram(P[c]*bb*R)
            z[:,c]=constrained(Fg[c],cross@w[:,c].T,w[:,c].sum(1)).T
        Gi=np.einsum("ica,cstab,icb->ist",z,G,z,optimize=True)
        Ci=np.einsum("ica,cstab,icb->ist",z,C,w,optimize=True)
        vp=np.empty_like(v)
        for i in range(32):
            D=np.diag(np.diag(Ti[i]))
            vp[:,i]=constrained(Gi[i]+ridge*D,(Ci[i]+ridge*D)@v[:,i].T,v[:,i].sum(1)).T
        e1=(np.einsum("i,ica,cab,icb->",importance,z,Fg,z)
            -2*np.einsum("i,ica,cab,icb->",importance,z,Fc,w)+source1)/source1
        e2=(np.einsum("ois,ist,oit->",vp,Gi,vp)
            -2*np.einsum("ois,ist,oit->",vp,Ci,v)+source2)/source2
        dv=vp-v
        reg=np.einsum("ois,is,ois->",dv,np.diagonal(Ti,axis1=1,axis2=2),dv)/source2
        objective=e1+e2+ridge*reg
        records.append([gh,gw,objective,e1,e2,reg,np.linalg.norm(z)/np.linalg.norm(w),np.linalg.norm(dv)/np.linalg.norm(v)])
        allw.append(z);allv.append(vp)
records=np.array(records)
order=np.argsort(records[:,2])
print("Columns: gh, gw, objective, E1, E2, second-change penalty, first coefficient gain, second relative change")
for i in order[:15]:
    print(i,np.round(records[i],5))
np.savez("/work/split_designs.npz",records=records,w=np.stack(allw),v=np.stack(allv),U=U,order=order)
# Save a valid provisional answer chosen only by the declared weight-space objective.
best=order[0]
ans={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
ans["conv1_w"]=np.einsum("ac,oaij->ocij",U,allw[best].reshape(32,3,3,5))
ans["conv2_w"]=allv[best].reshape(64,32,5,3)
np.savez("/work/answer.npz",**ans)
print("Provisional design index:",best)

# WHY: Build a robust, weight-only blur correction with boundary-sum constraints and minimax spectral gain restoration.
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
d=np.load("/work/source_weights.npz")
b=np.load("/work/projection_basis.npz")
bd=np.load("/work/boundary_design.npz")
F,Q,be,U=[b[n] for n in ["F","Q","beta","U"]]
HH,VV=b["HH"],b["VV"]
M1,M2=bd["M1"],bd["M2"]
bb=be[:,None]*be[None,:]
w=np.einsum("ac,ocij->oaij",U,d["conv1_w"]).reshape(32,3,15)
v=d["conv2_w"].reshape(64,32,15)

def spectrum(power):
    p=np.stack([Q**(-power),Q**(-power-.5),Q**(-power-.5)])
    p[0]/=p[0].sum()
    for c in [1,2]:
        p[c]*=.1/p[c].sum()
    return p
Ps=np.stack([spectrum(1.),spectrum(1.5)])
Pm=Ps.mean(0)
def firstgram(s):
    return np.einsum("abf,cdg,fg->acbd",HH,VV,s,optimize=True).reshape(15,15)
Gs=np.array([[firstgram(p*bb**2) for p in sp] for sp in Ps])
Cs=np.array([[firstgram(p*bb) for p in sp] for sp in Ps])
Ts=np.array([[firstgram(p) for p in sp] for sp in Ps])
G,C,T=Gs.mean(0),Cs.mean(0),Ts.mean(0)

base=np.empty_like(w);direction=np.empty_like(w)
for c in range(3):
    A=solve(G[c],M1.T,assume_a="pos")
    R=solve(M1@A,np.eye(6),assume_a="pos")
    base[:,c]=(A@R@(M1@w[:,c].T)).T
    a=solve(G[c],C[c]@w[:,c].T,assume_a="pos")
    direction[:,c]=(a-A@R@(M1@a)).T

# Match gains conservatively: minimize worst log energy distortion over the two spectral norms.
target=np.einsum("ica,pcab,icb->pi",w,Ts,w)
aa=np.einsum("ica,pcab,icb->pi",direction,Gs,direction)
ab=np.einsum("ica,pcab,icb->pi",base,Gs,direction)
bb0=np.einsum("ica,pcab,icb->pi",base,Gs,base)
gains=np.zeros(32)
for i in range(32):
    def objective(t):
        ratio=(aa[:,i]*t*t+2*ab[:,i]*t+bb0[:,i])/target[:,i]
        return np.max(np.abs(np.log(np.maximum(ratio,1e-30))))
    result=minimize_scalar(objective,bounds=(.1,5.),method="bounded",
                           options={"xatol":1e-11})
    gains[i]=result.x
z=base+gains[:,None,None]*direction

# Exact finite-image Gram matrices for the two linear convolution factors.
def path_basis(second_offsets,first_offsets):
    a=np.zeros((len(second_offsets),len(first_offsets),16,64))
    for u,s in enumerate(second_offsets):
        feat=2*np.arange(16)+s
        for q,t in enumerate(first_offsets):
            pixel=2*feat+t
            ok=(feat>=0)&(feat<32)&(pixel>=0)&(pixel<64)
            a[u,q,ok]=F[pixel[ok]]
    return a
H=path_basis(range(-2,3),range(-1,2))
V=path_basis(range(-1,2),range(-2,3))
HG=np.einsum("uapf,vbpf->uavbf",H,H).reshape(225,64)
VG=np.einsum("uapf,vbpf->uavbf",V,V).reshape(225,64)
def pathgram(s):
    q=(HG@s@VG.T).reshape(5,3,5,3,3,5,3,5)
    return q.transpose(0,4,2,6,1,5,3,7).reshape(15,15,15,15)
T2=np.stack([pathgram(p) for p in Pm])
C2=np.stack([pathgram(p*bb) for p in Pm])
G2=np.stack([pathgram(p*bb**2) for p in Pm])
Gi=np.einsum("ica,cstab,icb->ist",z,G2,z,optimize=True)
Ci=np.einsum("ica,cstab,icb->ist",z,C2,w,optimize=True)
Ti=np.einsum("ica,cstab,icb->ist",w,T2,w,optimize=True)
vp=np.empty_like(v)
for i in range(32):
    D=np.diag(np.diag(Ti[i]))
    A=Gi[i]+.2*D
    r=(Ci[i]+.2*D)@v[:,i].T
    a=solve(A,r,assume_a="pos")
    h=solve(A,M2.T,assume_a="pos")
    a+=h@solve(M2@h,M2@(v[:,i].T-a),assume_a="pos")
    vp[:,i]=a.T

ans={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
ans["conv1_w"]=np.einsum("ac,oaij->ocij",U,z.reshape(32,3,3,5))
ans["conv2_w"]=vp.reshape(64,32,5,3)
np.savez("/work/answer.npz",**ans)
np.savez("/work/final_design_details.npz",gains=gains,w=z,v=vp,
         M1=M1,M2=M2,Ps=Ps,base=base,direction=direction,
         Gs=Gs,Cs=Cs,Ts=Ts,Gi=Gi,Ci=Ci,Ti=Ti,U=U)

energies=np.einsum("ica,pcab,icb->pi",z,Gs,z)
errors=(energies-2*np.einsum("ica,pcab,icb->pi",z,Cs,w)+target).sum(1)/target.sum(1)
print("Contrast gains:",np.round(gains,3))
print("Filter energy-ratio ranges for the two metrics:",
      [(float(x.min()),float(x.max())) for x in energies/target])
print("First-layer relative squared operator errors:",errors)
print("Boundary-sum constraint errors, conv1/conv2:",
      np.max(abs(np.einsum("sa,ica->ics",M1,z-w))),
      np.max(abs(np.einsum("sa,oia->ois",M2,vp-v))))
t2=np.einsum("ois,ist,oit->",v,Ti,v)
for name,a in [("unchanged second layer",v),("corrected second layer",vp)]:
    e2=(np.einsum("ois,ist,oit->",a,Gi,a)
        -2*np.einsum("ois,ist,oit->",a,Ci,v)+t2)/t2
    print(name,"relative squared path-operator error:",e2)
print("Coefficient norm gain conv1:",np.linalg.norm(z)/np.linalg.norm(w))
print("Relative coefficient change conv2:",np.linalg.norm(vp-v)/np.linalg.norm(v))
print("Largest submitted magnitude:",max(float(np.max(abs(x))) for x in ans.values()))

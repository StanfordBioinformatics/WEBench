# WHY: Measure coefficient-space gains, boundary constant-response errors, and spectral residuals of the analytic projections.
import numpy as np
d=np.load("/work/source_weights.npz")
p=np.load("/work/first_layer_projection.npz")
b=np.load("/work/projection_basis.npz")
w=d["conv1_w"]
U=b["U"]
wr=np.einsum("ac,ocij->oaij",U,w).reshape(32,3,15)
HH,VV,Q,be=[b[n] for n in ["HH","VV","Q","beta"]]
bb=be[:,None]*be[None,:]
def gram(s):
    return np.einsum("abf,cdg,fg->acbd",HH,VV,s,optimize=True).reshape(15,15)
# These are prescribed Sobolev filter metrics, not statistics from images.
powers=[1.,1.5,1.5]
Ps=[Q**(-x) for x in powers]
for i in [1,2]: Ps[i] *= .1*Ps[0].sum()/Ps[i].sum()
Gs=np.stack([gram(x*bb**2) for x in Ps])
Cs=np.stack([gram(x*bb) for x in Ps])
Ts=np.stack([gram(x) for x in Ps])
def energies(z):
    aa=np.einsum("oci,cij,ocj->o",z,Gs,z)
    at=np.einsum("oci,cij,ocj->o",z,Cs,wr)
    tt=np.einsum("oci,cij,ocj->o",wr,Ts,wr)
    return aa,at,tt
for power in [0.75,1.,1.25,1.5,2.]:
    z=np.einsum("ab,ocb->oca",p[str(power)],wr)
    aa,at,tt=energies(z)
    corr=at/np.sqrt(aa*tt)
    gain=np.sqrt(tt/aa)
    zz=np.einsum("ac,oaij->ocij",U,z.reshape(32,3,3,5))
    print("\npower",power)
    print("Filter norm-restoration factors:",np.round(gain,2))
    print("Filter angles (cosines):",np.round(corr,2))
    for name,hs,ws in [("interior",slice(None),slice(None)),
                      ("top",slice(1,None),slice(None)),
                      ("left",slice(None),slice(2,None)),
                      ("right",slice(None),slice(None,4)),
                      ("top-left",slice(1,None),slice(2,None))]:
        old=w[:,:,hs,ws].sum((2,3))
        new=zz[:,:,hs,ws].sum((2,3))
        print(name,"constant-response relative change",round(np.linalg.norm(new-old)/np.linalg.norm(old),3),
              "max coefficient sum change",round(np.max(abs(new-old)),3))
np.savez("/work/first_metric.npz", Gs=Gs,Cs=Cs,Ts=Ts,U=U)

# WHY: Measure the designed kernels under alternative analytic frequency metrics and inspect padding-related weight sums.
import numpy as np
d = np.load("/work/source_arrays.npz")
s = np.load("/work/operator_design.npz")
K = d["conv1_w"].reshape(32,3,15)
H = s["H_energy"]
C = s["colour_metric"]
N=64
om=s["omega"]
scale=np.sqrt(2.)*np.ones(N); scale[[0,-1]]=1.
def gram(offsets):
    ix=2*np.arange(32)[None,:]+np.array(offsets)[:,None]
    U=np.cos(ix[:,:,None]*om)*scale
    U*=((ix>=0)&(ix<64))[:,:,None]
    return np.einsum("iqk,jqk->ijk",U,U)/32
Gy,Gx=gram([-1,0,1]),gram([-2,-1,0,1,2])
lam=np.cos(om[:,None]*np.arange(-5,6))@d["cam_blur"]
modes=np.cos(np.arange(N)[:,None]*om)*scale
me=(modes*modes).mean(0)
def norm(T,Q):
    return np.einsum("oci,ij,odj,cd->o",T,Q,T,C)
for exponent in [1.5,2.,2.5,3.]:
    P=((np.pi/(2*N))**2+om[:,None]**2+om[None,:]**2)**(-exponent/2)
    P/=np.einsum("kl,k,l->",P,me,me)
    def Q(power):
        spec=P*(lam[:,None]*lam[None,:])**power
        return np.einsum("abk,cdl,kl->acbd",Gy,Gx,spec,optimize=True).reshape(15,15)
    E,D,A=Q(0),Q(1),Q(2)
    nK,nH=norm(K,E),norm(H,A)
    alignment=np.einsum("oci,ij,odj,cd->o",H,D,K,C)/np.sqrt(nK*nH)
    print("Spectrum exponent:",exponent,
          "energy-norm ratio min/median/max:", np.round([np.sqrt(nH/nK).min(),np.median(np.sqrt(nH/nK)),np.sqrt(nH/nK).max()],3),
          "median alignment:",round(np.median(alignment),3))
    print("Source kernel metric norms:",np.round(np.sqrt(nK),3))
for name,yr,xr in [
    ("interior",slice(None),slice(None)),
    ("top",slice(1,None),slice(None)),
    ("left",slice(None),slice(2,None)),
    ("right",slice(None),slice(None,-1)),
    ("top-left",slice(1,None),slice(2,None)),
    ("top-right",slice(1,None),slice(None,-1))]:
    err=(H.reshape(32,3,3,5)[:,:,yr,xr]-K.reshape(32,3,3,5)[:,:,yr,xr]).sum(axis=(2,3))
    size=np.sqrt(np.einsum("oc,cd,od->o",err,C,err))
    print(name,"boundary sum error norm median/max:",np.median(size),size.max())

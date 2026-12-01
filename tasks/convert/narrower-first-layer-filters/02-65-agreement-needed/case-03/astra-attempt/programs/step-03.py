# WHY: Compute constrained kernel projections and spectral energies from weights
# under a fixed analytic prior. This neither generates images nor runs a network.
import numpy as np
N=256
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
ix=np.array([i for i,(y,x) in enumerate(pos) if abs(x)<=1])
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
U/=np.linalg.norm(U,axis=1)[:,None]
w=np.array(W["conv1_w"])
wu=np.einsum("kc,ocuv->okuv",U,w).reshape(32,3,15)
Cs=[]; Ts=[]; qs=[]
for alpha in [2.2,2.8,2.8]:
    S=(fx*fx+fy*fy+(1/64)**2)**(-alpha/2)
    c=np.fft.ifft2(S).real
    c/=c[0,0]
    delta=pos[:,None,:]-pos[None,:,:]
    C=c[delta[:,:,0]%N,delta[:,:,1]%N]
    A=C[np.ix_(ix,ix)]
    T=np.linalg.solve(A,C[ix,:])
    q=np.linalg.solve(A,np.ones(9))
    q/=q.sum()
    T+=q[:,None]*(1-T.sum(axis=0))[None,:]
    Cs.append(C); Ts.append(T); qs.append(q)
Cs=np.array(Cs); Ts=np.array(Ts); qs=np.array(qs)
v=np.einsum("kij,okj->oki",Ts,wu)
dc=wu.sum(axis=2)
base=dc[:,:,None]*qs[None,:,:]
res=v-base
rgbpower=np.array([2.8,.1,.1])
Et=np.einsum("oki,kij,okj,k->o",v,Cs[:,ix][:,:,ix],v,rgbpower)
Es=np.einsum("oki,kij,okj,k->o",wu,Cs,wu,rgbpower)
Eb=np.einsum("oki,kij,okj,k->o",base,Cs[:,ix][:,:,ix],base,rgbpower)
Er=np.einsum("oki,kij,okj,k->o",res,Cs[:,ix][:,:,ix],res,rgbpower)
gain=np.sqrt(np.maximum(Es-Eb,0)/np.maximum(Er,1e-20))
vnorm=base+gain[:,None,None]*res
En=np.einsum("oki,kij,okj,k->o",vnorm,Cs[:,ix][:,:,ix],vnorm,rgbpower)
print("luminance mapping for leftmost middle-row coefficient:")
print(Ts[0,:,5].reshape(3,3))
print("chromatic mapping for leftmost middle-row coefficient:")
print(Ts[1,:,5].reshape(3,3))
print("luminance mapping for upper-left coefficient:")
print(Ts[0,:,0].reshape(3,3))
print("filter: source energy, projected/source energy, residual gain, matched/source energy")
for o in range(32):
    print(o,*(round(float(z),4) for z in [Es[o],Et[o]/Es[o],gain[o],En[o]/Es[o]]))
print("sum errors",np.max(np.abs(vnorm.sum(axis=2)-dc)))
print("weighted total projected/source energy",np.sum(Et)/np.sum(Es))
np.savez("/work/projection_analysis.npz",U=U,pos=pos,ix=ix,Cs=Cs,Ts=Ts,qs=qs,wu=wu,v=v,vnorm=vnorm,gain=gain,rgbpower=rgbpower)

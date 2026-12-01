# WHY: Check weight-transform robustness across analytic spectra and inspect
# low-frequency moments. These are Fourier transforms of kernels, not images.
import numpy as np
z=np.load("/work/source_weights.npz")
pr=np.load("/work/refined_prior.npz")
designs=np.load("/work/kernel_designs.npz")
coords=pr["coords"]; Cc=pr["Cc"]; Q=pr["Q"]
src=np.einsum("ac,ocij->oaij",Q,z["conv1_w"]).reshape(32,3,15)
I=np.flatnonzero(abs(coords[:,1])<=1); small=coords[I]
N=256; f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij"); r2=fy*fy+fx*fx
dy=coords[:,0,None]-coords[None,:,0]; dx=coords[:,1,None]-coords[None,:,1]
def energies(w,R):
    return np.einsum("oci,ij,cd,odj->o",w,R,Cc,w)
def spatial(alpha,blur):
    p=(r2+np.exp(2*pr["parameters"][2]))**(-alpha/2)*np.exp(-4*np.pi**2*blur*blur*r2)
    c=np.fft.ifft2(p).real; c/=c[0,0]
    return c[dy%N,dx%N]
sel=[0,8,10,14,18,22,30,31]
for name in ("individual_energy","joint_gram","per_colour_gram","half_colour_energy"):
    u=np.einsum("ac,ocij->oaij",Q,designs[name]).reshape(32,3,9)
    print("\n",name,"(selected filters",sel,")")
    for da,ds in [(0,0),(-.4,0),(.4,0),(0,-.2),(0,.2)]:
        R=spatial(pr["parameters"][0]+da,pr["parameters"][1]+ds)
        ratio=np.sqrt(energies(u,R[np.ix_(I,I)])/energies(src,R))
        print("delta alpha/blur",da,ds,"spectral norm ratios",np.round(ratio[sel],3))
    # Moment discrepancy in the physically interpretable summed-colour kernel.
    sw=z["conv1_w"].sum(1).reshape(32,15)
    tw=designs[name].sum(1).reshape(32,9)
    print("filter30 horizontal/vertical first moments source:",
          np.round(sw[30]@coords[:,[1,0]],3),"target:",
          np.round(tw[30]@small[:,[1,0]],3))
# Source-vs-target spatial autocorrelation of individual kernels at stride-two lags.
lags=[(0,0),(0,2),(2,0),(2,2)]
a,s=pr["parameters"][:2]
p=(r2+np.exp(2*pr["parameters"][2]))**(-a/2)*np.exp(-4*np.pi**2*s*s*r2)
cv=np.fft.ifft2(p).real; cv/=cv[0,0]
print("\nStride-two normalized spectral autocorrelations, filters 22 and 30:")
for name in ("source","individual_energy","per_colour_gram","half_colour_energy"):
    if name=="source": vv,cc=src,coords
    else:
        vv=np.einsum("ac,ocij->oaij",Q,designs[name]).reshape(32,3,9); cc=small
    di=cc[:,0,None]-cc[None,:,0]; dj=cc[:,1,None]-cc[None,:,1]
    vals=[]
    for ly,lx in lags:
        rr=cv[(di+ly)%N,(dj+lx)%N]
        vals.append(energies(vv,rr))
    vals=np.stack(vals,1)
    vals/=vals[:,0,None]
    print(name,np.round(vals[[22,30]],3))

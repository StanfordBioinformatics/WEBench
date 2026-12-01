# WHY: Analyze padding-aware kernel projection and norm preservation using weights and geometry only.
import numpy as np
d = np.load("/work/source_weights.npz")
w = d["conv1_w"].reshape(32,3,15)
src = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.flatnonzero(np.abs(src[:,1]) <= 1)
N=512
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
S=np.exp(-.5**2*r2)/(r2+(2*np.pi/64)**2)
c=np.fft.ifft2(S).real
c/=c[0,0]
dif=src[:,None,:]-src[None,:,:]
C=c[dif[:,:,0]%N,dif[:,:,1]%N]
centers=2*np.arange(32)
visible=[]
for y,x in src:
    vy=(centers+y>=0)&(centers+y<64)
    vx=(centers+x>=0)&(centers+x<64)
    visible.append(np.outer(vy,vx).ravel())
visible=np.array(visible,dtype=np.float64)
coverage=visible@visible.T/1024
rgb=np.array([[1.,.95,.90],[.95,1.,.94],[.90,.94,1.]])

def norms(v,G):
    return np.einsum("oci,cd,odj,ij->o",v,rgb,v,G)

def build(G):
    A=G[np.ix_(idx,idx)]
    P=np.linalg.solve(A,G[idx,:])
    q=np.linalg.solve(A,np.ones(9)); q/=q.sum()
    P+=q[:,None]*(1-P.sum(axis=0))
    u=w@P.T
    base=w.sum(axis=2)[:,:,None]*q
    ac=u-base
    vs=norms(w,G)
    vd=norms(base,A)
    va=norms(ac,A)
    gain=np.sqrt(np.maximum(vs-vd,0)/np.maximum(va,1e-30))
    out=base+gain[:,None,None]*ac
    return out,P,gain,vs-vd

for frac in [0., .5, 1.]:
    G=C*((1-frac)+frac*coverage)
    out,P,gain,avail=build(G)
    print("\nBoundary weighting:",frac)
    print("Left outer middle mapping:\n",np.round(P[:,5].reshape(3,3),4))
    print("Right outer middle mapping:\n",np.round(P[:,9].reshape(3,3),4))
    print("Gains:",np.round(gain,4))
    print("Min available non-DC squared norm:",avail.min())
    print("Max RGB-sum error:",np.max(np.abs(out.sum(axis=2)-w.sum(axis=2))))
    for label,H in [("interior",C),("full grid",C*coverage)]:
        A=H[np.ix_(idx,idx)]
        vs=norms(w,H)
        vt=norms(out,A)
        cross=np.einsum("oci,cd,odj,ij->o",w,rgb,out,H[:,idx])
        print(label,"relative spectral error:",np.sum(vs+vt-2*cross)/vs.sum(),
              "norm ratio range:",np.sqrt(vt/vs).min(),np.sqrt(vt/vs).max())

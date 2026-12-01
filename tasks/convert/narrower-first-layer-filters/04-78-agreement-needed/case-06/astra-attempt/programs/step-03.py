# WHY: Derive constrained spatial projections using fixed analytic spectral priors,
# and measure weight-space approximation error and norm loss. No images are made.
import numpy as np
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]
xy=np.array([(y,x) for y in (-1,0,1) for x in (-2,-1,0,1,2)])
inside=np.where(np.abs(xy[:,1])<=1)[0]
Q=np.array([[1/np.sqrt(3),1/np.sqrt(2),1/np.sqrt(6)],
            [1/np.sqrt(3),0,-2/np.sqrt(6)],
            [1/np.sqrt(3),-1/np.sqrt(2),1/np.sqrt(6)]])
wc=np.einsum("ocuv,ca->oauv",w,Q).reshape(32,3,15)
amp=np.array([2.65,.25,.10])
N=512
freq=np.fft.fftfreq(N)*2*np.pi
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fx*fx+fy*fy
pixel=np.sinc(fx/(2*np.pi))**2*np.sinc(fy/(2*np.pi))**2
diff=xy[:,None,:]-xy[None,:,:]

def cov(alpha, use_pixel=True):
    spec=(r2+(2*np.pi/64)**2)**(-alpha/2)
    if use_pixel: spec*=pixel
    c=np.fft.ifft2(spec).real
    return c[diff[:,:,0]%N,diff[:,:,1]%N]/c[0,0]

def projection(C):
    T=C[np.ix_(inside,inside)]
    A=np.linalg.solve(T,C[inside,:]).T
    h=np.linalg.solve(T,np.ones(9)); h/=h.sum()
    A+=(np.ones(15)-A.sum(axis=1))[:,None]*h
    return A,h,T

for alpha in (2.,2.25,2.5,2.75,3.):
    Cs=np.array([cov(alpha),cov(alpha+.5),cov(alpha+.5)])
    ps=[projection(C) for C in Cs]
    A=np.array([p[0] for p in ps])
    hh=np.array([p[1] for p in ps])
    T=np.array([p[2] for p in ps])
    v=np.einsum("oaj,ajk->oak",wc,A)
    embed=np.zeros_like(wc); embed[:,:,inside]=v
    err=embed-wc
    norm2=np.einsum("oai,aij,oaj,a->o",wc,Cs,wc,amp)
    vnorm2=np.einsum("oai,aij,oaj,a->o",v,T,v,amp)
    err2=np.einsum("oai,aij,oaj,a->o",err,Cs,err,amp)
    dc=wc.sum(axis=2)[:,:,None]*hh[None,:,:]
    dc2=np.einsum("oai,aij,oaj,a->o",dc,T,dc,amp)
    hp=v-dc
    hp2=np.einsum("oai,aij,oaj,a->o",hp,T,hp,amp)
    gain=np.sqrt(np.maximum(norm2-dc2,0)/np.maximum(hp2,1e-15))
    print("\nALPHA",alpha,"chroma",alpha+.5)
    print("Relative weighted kernel error:",np.round(np.sqrt(err2/norm2),3))
    print("Full norm-preserving zero-DC gain:",np.round(gain,3))
    print("Source weighted kernel norms:",np.round(np.sqrt(norm2),3))
    print("Total relative error:",np.sqrt(err2.sum()/norm2.sum()),
          "norm ratio range:",np.sqrt(vnorm2/norm2).min(),np.sqrt(vnorm2/norm2).max())
    if alpha==2.25:
        print("Projection of left outer-middle tap to 3x3:\n",A[0,5].reshape(3,3))
        print("Projection of left outer-top tap to 3x3:\n",A[0,0].reshape(3,3))
        print("Chroma left outer-middle tap:\n",A[1,5].reshape(3,3))
        np.savez("/work/spectral_analysis.npz",Q=Q,amp=amp,Cs=Cs,A=A,hh=hh,T=T,
                 projected=v,gain=gain)

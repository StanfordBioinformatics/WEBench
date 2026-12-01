# WHY: Construct analytic spatial covariance metrics and measure weight-only kernel projections; no images or network evaluations are used.
import numpy as np
from scipy.linalg import solve
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
Q = np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
Q /= np.linalg.norm(Q,axis=1,keepdims=True)
wc = np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
src = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel = np.flatnonzero(np.abs(src[:,1])<=1)
N=512
freq = 2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fx*fx+fy*fy
bilinear=(np.sinc(fx/(2*np.pi))*np.sinc(fy/(2*np.pi)))**4
def covariance(alpha, blur):
    S=(r2+(2*np.pi/128)**2)**(-alpha/2)
    S*=bilinear**blur
    C=np.fft.ifft2(S).real
    C/=C[0,0]
    delta=src[:,None,:]-src[None,:,:]
    return C[delta[:,:,0]%N,delta[:,:,1]%N]
def projection(C):
    A=C[np.ix_(sel,sel)]
    R=C[np.ix_(sel,np.arange(15))]
    inv1=solve(A,np.ones(9),assume_a="pos")
    q=inv1/inv1.sum()
    T=solve(A,R,assume_a="pos")
    T+=q[:,None]*(1-T.sum(axis=0))
    return A,T,q
models=[]
for alpha,blur in [(2.,0.),(2.2,0.),(2.,1.),(2.2,1.),(2.5,1.)]:
    Cs=np.stack([covariance(alpha,blur),covariance(alpha+.3,blur),covariance(alpha+.3,blur)])
    Ps=[projection(C) for C in Cs]
    A=np.stack([p[0] for p in Ps]); T=np.stack([p[1] for p in Ps]); q=np.stack([p[2] for p in Ps])
    v=np.einsum("kij,okj->oki",T,wc)
    dc=wc.sum(axis=2)
    carrier=dc[:,:,None]*q[None,:,:]
    contrast=v-carrier
    color=np.array([2.8,.1,.1])
    energy=lambda f,C: np.einsum("oki,kij,okj,k->o",f,C,f,color)
    es=energy(wc,Cs); ep=energy(v,A); ed=energy(carrier,A); ea=energy(contrast,A)
    scale=np.sqrt(np.maximum(es-ed,0)/np.maximum(ea,1e-30))
    vn=carrier+scale[:,None,None]*contrast
    cross=np.einsum("oki,kij,okj,k->o",v,Cs[:,sel,:],wc,color)
    corr=cross/np.sqrt(es*ep)
    err=es+ep-2*cross
    crossn=np.einsum("oki,kij,okj,k->o",vn,Cs[:,sel,:],wc,color)
    errn=es+energy(vn,A)-2*crossn
    print("\nalpha",alpha,"bilinear power",blur)
    print("C(1,0), C(2,0):",np.round(Cs[0,7,[6,5]],4))
    print("projection of outer-middle tap onto 3x3:\n",np.round(T[0,:,5].reshape(3,3),3))
    print("source metric energies:",np.round(es,3))
    print("projection correlations:",np.round(corr,3))
    print("contrast norm-restoring scales:",np.round(scale,3))
    print("aggregate relative error: projection",round(float(err.sum()/es.sum()),4),
          "energy-preserving",round(float(errn.sum()/es.sum()),4))
    models.append((alpha,blur,Cs,A,T,q,v,vn,es,scale))
np.savez("/work/projection_analysis.npz", Q=Q, src=src, sel=sel,
         **{f"m{i}_{name}":value for i,m in enumerate(models)
            for name,value in zip(["alpha","blur","Cs","A","T","q","v","vn","es","scale"],m)})

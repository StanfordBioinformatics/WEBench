# WHY: Evaluate weight-only quadratic norms under fixed spatial/colour metrics;
# folded batch-normalisation suggests roughly comparable filter scales.
import numpy as np
S=np.load("/work/source_weights.npz")
w=S["conv1_w"].reshape(32,3,15)
N=256
f=np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
yy,xx=np.meshgrid(np.arange(-1,2),np.arange(-2,3),indexing="ij")
pos=np.stack([yy.ravel(),xx.ravel()],axis=1)
d=pos[:,None,:]-pos[None,:,:]
records=[]
for alpha in [1.6,2.,2.4,2.8,3.2]:
    for sigma in [0.,.25,.4,.55,.7]:
        spec=(r2+(1/64)**2)**(-alpha/2)*np.exp(-4*np.pi**2*sigma*sigma*r2)
        cov=np.fft.ifft2(spec).real
        cov/=cov[0,0]
        C=cov[d[:,:,0]%N,d[:,:,1]%N]
        for rho in [.7,.8,.9,.95,.98]:
            K=(1-rho)*np.eye(3)+rho*np.ones((3,3))
            norms=np.einsum("oci,cd,ij,odj->o",w,K,C,w)
            log=np.log(norms)
            spread=np.sqrt(np.mean((log-log.mean())**2))
            records.append((spread,alpha,sigma,rho,norms))
records.sort(key=lambda t:t[0])
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print("Best weight-scale consistency metrics: spread, exponent, blur, colour correlation")
for rec in records[:20]:
    print(rec[:4])
for alpha,sigma,rho in [(2.,0.,.9),(2.,.4,.9),(2.4,.4,.9),(2.8,0.,.9),(3.2,0.,.9),
                        records[0][1:4]]:
    rec=next(t for t in records if t[1:4]==(alpha,sigma,rho))
    norms=rec[4]
    print("\nMetric",alpha,sigma,rho,"log-scale spread",rec[0],"geometric mean",np.exp(np.log(norms).mean()))
    print("Filter quadratic norms:",norms)
    print("Norms / geometric mean:",norms/np.exp(np.log(norms).mean()))
print("Bias-versus-DC weight summary (no activation evaluation):")
D=S["conv1_w"].sum(axis=(2,3))
coef=np.linalg.lstsq(np.column_stack([np.ones(32),D]),S["conv1_b"],rcond=None)[0]
print("Bias/DC least-squares coefficients:",coef)
print("Residual RMS:",np.sqrt(np.mean((S["conv1_b"]-np.column_stack([np.ones(32),D])@coef)**2)))

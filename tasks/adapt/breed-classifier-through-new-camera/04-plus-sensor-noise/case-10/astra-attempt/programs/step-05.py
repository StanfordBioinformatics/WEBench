# WHY: Explore stationary positive covariance metrics using only first-layer coefficient Gram matrices.
import numpy as np
from scipy.optimize import nnls
D = np.load("/work/source_weights.npz")
K = D["conv1_w"].reshape(32,3,15)
xy = np.array([(i-1,j-2) for i in range(3) for j in range(5)])
delta = xy[:,None,:]-xy[None,:,:]
U = np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
U /= np.linalg.norm(U,axis=1,keepdims=True)
KU = np.einsum("ocp,dc->odp", K, U)
N=128
f = 2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2 = fx*fx+fy*fy
records=[]
for alpha in [0.8,1.0,1.2,1.4,1.6]:
    for cutoff in [0.05,0.1,0.2,0.4]:
        spec=(r2+cutoff**2)**(-alpha)
        ac=np.fft.ifft2(spec).real
        ac/=ac[0,0]
        R=ac[delta[:,:,0]%N,delta[:,:,1]%N]
        Q=np.einsum("odp,pq,odq->od",KU,R,KU)
        coef,_=nnls(Q,np.ones(32))
        lengths=Q@coef
        rms=np.sqrt(np.mean((lengths-1)**2))
        records.append((rms,alpha,cutoff,coef,lengths,ac[1,0],ac[2,0]))
for rec in sorted(records,key=lambda a:a[0])[:8]:
    rms,a,c,coef,lengths,r1,r2_=rec
    print("metric residual",round(rms,4),"alpha",a,"cutoff",c,
          "mode coefficients",np.round(coef,3),
          "local correlations",np.round([r1,r2_],3))
best=min(records,key=lambda a:a[0])
print("best metric squared filter norms:",np.round(best[4],3))
print("This metric has arbitrary scale because the folded BN scales are unavailable.")

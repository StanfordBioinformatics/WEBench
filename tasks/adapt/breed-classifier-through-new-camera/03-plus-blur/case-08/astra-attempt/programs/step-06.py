# WHY: Build exact finite reflected-blur coefficient Gram matrices under a
# stationary spectral metric. This operates on shift/blur matrices, not inputs.
import numpy as np
from scipy.optimize import nnls
N=64
tap=np.asarray(W["cam_blur"])
B=np.zeros((N,N))
for i in range(N):
    for d,a in zip(range(-5,6),tap):
        j=i+d
        if j<0: j=-j
        if j>=N: j=2*N-2-j
        B[i,j]+=a
# Difference histograms for inner products of source and camera shift operators.
D=16
def tables(offsets):
    n=len(offsets)
    G=np.zeros((n,n,2*D+1))
    R=np.zeros_like(G)
    Q=np.zeros_like(G)
    for a,da in enumerate(offsets):
        for b,db in enumerate(offsets):
            for p in range(32):
                ia,ib=2*p+da,2*p+db
                if not (0<=ia<N and 0<=ib<N): continue
                G[a,b,ia-ib+D]+=1/32
                ii=np.flatnonzero(B[ia])
                jj=np.flatnonzero(B[ib])
                for i in ii:
                    R[a,b,i-ib+D]+=B[ia,i]/32
                    for j in jj:
                        Q[a,b,i-j+D]+=B[ia,i]*B[ib,j]/32
    return G,R,Q
gy,ry,qy=tables(range(-1,2))
gx,rx,qx=tables(range(-2,3))
def gram(yy,xx,C):
    return np.einsum("abk,kl,cdl->acbd",yy,C,xx,optimize=True).reshape(15,15)
F=256
ff=2*np.pi*np.fft.fftfreq(F)
omega2=ff[:,None]**2+ff[None,:]**2
base=(np.pi/64)**2+omega2
ids=np.arange(-D,D+1)%F
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
records=[]
saved={}
for alpha in np.arange(2.0,3.51,.1):
    for sigma in np.arange(0,1.01,.1):
        S=base**(-alpha/2)*np.exp(-sigma*sigma*omega2)
        C=np.fft.ifft2(S).real
        C/=C[0,0]
        C=C[np.ix_(ids,ids)]
        G=gram(gy,gx,C)
        H=np.einsum("oci,ij,odj->ocd",w,G,w)
        A=np.column_stack((H.sum((1,2)),np.diagonal(H,axis1=1,axis2=2)))
        coef,res=nnls(A,np.ones(32))
        records.append((res/np.sqrt(32),alpha,sigma,*coef))
records=np.asarray(records)
print("Stationary-metric best rows (norm RMS, exponent, smoothness, colour coefficients)")
for r in records[np.argsort(records[:,0])[:12]]:
    print(np.round(r,6))
best=records[np.argmin(records[:,0])]
_,alpha,sigma,*coef=best
S=base**(-alpha/2)*np.exp(-sigma*sigma*omega2)
C=np.fft.ifft2(S).real
C/=C[0,0]
C=C[np.ix_(ids,ids)]
G=gram(gy,gx,C); R=gram(ry,rx,C); Q=gram(qy,qx,C)
T=np.linalg.solve(Q,R)
Ccol=coef[0]*np.ones((3,3))+np.diag(coef[1:])
Ccol/=np.trace(Ccol)/3
print("Selected metric",alpha,sigma)
print("Normalized RGB covariance\n",Ccol)
print("Covariance at spatial offsets 0..6",C[D,D:D+7])
print("Average blurred variance",Q[7,7])
print("Gram eigenvalue minima",np.linalg.eigvalsh(G)[0],np.linalg.eigvalsh(Q)[0])
wd=w@T.T
v0=np.einsum("oci,ij,odj,cd->o",w,G,w,Ccol)
v1=np.einsum("oci,ij,odj,cd->o",wd,Q,wd,Ccol)
print("Retained squared coefficient norm fractions",np.round(v1/v0,4))
np.savez("/work/stationary_operator.npz",G=G,R=R,Q=Q,T=T,
         C=C,Ccol=Ccol,alpha=alpha,sigma=sigma,
         gy=gy,gx=gx,ry=ry,rx=rx,qy=qy,qx=qx,B=B)
np.save("/work/stationary_metric_grid.npy",records)

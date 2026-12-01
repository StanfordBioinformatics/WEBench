# WHY: Compute coefficient-space projections onto 3x3 support and inspect their norm loss and moment preservation.
import numpy as np
from scipy.linalg import solve
D=np.load("/work/source_weights.npz")
w=D["conv1_w"].reshape(32,3,15)
p=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep=np.where(np.abs(p[:,1])<=1)[0]
d=p[:,None]-p[None,:]
N=256
fy=np.fft.fftfreq(N)[:,None]; fx=np.fft.fftfreq(N)[None,:]
r2=fx*fx+fy*fy
# Average coefficient-mask overlaps from the exact first-layer padding geometry.
valid=[]
for i in range(32):
    for j in range(32):
        a=p+np.array([2*i,2*j])
        valid.append(np.all((a>=0)&(a<64),axis=1))
valid=np.array(valid,float)
boundary=valid.T@valid/len(valid)
for alpha,blur in [(2.4,.4),(3.,.2),(3.25,.15),(3.5,0.)]:
    spec=(r2+(1/64)**2)**(-alpha/2)*np.exp(-4*np.pi*np.pi*blur**2*r2)
    cov=np.fft.ifft2(spec).real; cov/=cov[0,0]
    S=cov[d[:,:,0]%N,d[:,:,1]%N]
    print("\nalpha, blur:",alpha,blur)
    for edge in [False,True]:
        G=S*boundary if edge else S
        A=G[np.ix_(keep,keep)]
        B=G[np.ix_(keep,np.arange(15))]
        P=solve(A,B,assume_a="pos")
        h=solve(A,np.ones(9),assume_a="pos"); h/=h.sum()
        P+=h[:,None]*(1-P.sum(axis=0))[None,:]
        wp=np.einsum("ij,ocj->oci",P,w)
        # The colour metric is used only for quadratic norms of weight tensors.
        C=np.full((3,3),.95); np.fill_diagonal(C,1.)
        old=np.einsum("ocp,cd,pq,odq->o",w,C,S,w)
        new=np.einsum("ocp,cd,pq,odq->o",wp,C,S[np.ix_(keep,keep)],wp)
        cross=np.einsum("ocp,cd,pq,odq->o",wp,C,S[np.ix_(keep,np.arange(15))],w)
        err=old+new-2*cross
        print("boundary-aware",edge, "norm retention",
              np.round(np.sqrt(new/old),3))
        print("relative metric error",round(float(np.sum(err)/np.sum(old)),4),
              "mean column-centre retention", np.round((p[keep,1]@P).reshape(3,5).mean(axis=0),3))
        print("projection of middle-row left outer coefficient:\n",np.round(P[:,5].reshape(3,3),3))
        if not edge:
            print("source metric norms",np.round(np.sqrt(old),3))

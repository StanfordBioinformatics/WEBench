# WHY: Derive camera-only affine coefficients and inspect weight-space blur inversion.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/original.npz")
M=z["cam_gain"][0]*z["cam_mix"]
gam=z["cam_gamma"]
r=M.sum(1)
def moment(power, rr):
    return ((1+rr)**(power+1)-(1-rr)**(power+1))/(2*rr*(power+1))
# t=2u-1 uniform on [-r,r], standardized camera response s=2((1+t)^g-1).
for fraction in (1.0,0.8,0.6):
    rr=r*fraction
    Ey=2*(moment(gam,rr)-1)
    Ety=2*(moment(gam+1,rr)-moment(gam,rr))
    forward_slope=Ety/(2*rr**2/3)
    inv_slope=1/forward_slope
    intercept=-Ey*inv_slope
    Eyy=4*(moment(2*gam,rr)-2*moment(gam,rr)+1)
    inv_ls=2*Ety/(Eyy-Ey*Ey)
    print("range fraction",fraction)
    print("Legendre inverse slope",inv_slope,"offset",intercept)
    print("inverse equation L2 slope",inv_ls,"offset",-Ey*inv_ls)
    print("photo standardized offset at grey",np.linalg.solve(M,intercept))
# Weighted projection of spatial kernel tensors through the specified blur.
N=192
w=2*np.pi*np.fft.fftfreq(N)
wy,wx=np.meshgrid(w,w,indexing="ij")
d=np.array([(h,v) for h in (-1,0,1) for v in (-2,-1,0,1,2)])
E=np.exp(-1j*(wy.ravel()[:,None]*d[:,0]+wx.ravel()[:,None]*d[:,1]))
taps=z["cam_blur"]; offs=np.arange(-5,6)
B1=np.cos(w[:,None]*offs)@taps
B=(B1[:,None]*B1[None,:]).ravel()
K=z["conv1_w"].reshape(96,15)
for power in (1.5,2.0,2.5,3.0):
    P=(wy.ravel()**2+wx.ravel()**2+(2*np.pi/64)**2)**(-power/2)
    G=(E.conj().T@(P[:,None]*B[:,None]**2*E)).real/(N*N)
    H=(E.conj().T@(P[:,None]*B[:,None]*E)).real/(N*N)
    Q=(E.conj().T@(P[:,None]*E)).real/(N*N)
    T=solve(G,H,assume_a="pos")
    # Impose exact DC preservation for every spatial kernel.
    Gi1=solve(G,np.ones(15),assume_a="pos")
    T += np.outer(Gi1/(Gi1.sum()),np.ones(15)-np.ones(15)@T)
    L=K@T.T
    err=np.einsum("bi,ij,bj->",L,G,L)-2*np.einsum("bi,ij,bj->",L,H,K)+np.einsum("bi,ij,bj->",K,Q,K)
    base=np.einsum("bi,ij,bj->",K,G,K)-2*np.einsum("bi,ij,bj->",K,H,K)+np.einsum("bi,ij,bj->",K,Q,K)
    target=np.einsum("bi,ij,bj->",K,Q,K)
    print("spectrum power",power, "relative operator residual",np.sqrt(max(err,0)/target),
          "uncompensated",np.sqrt(base/target), "kernel norm gain",np.linalg.norm(L)/np.linalg.norm(K),
          "condition",np.linalg.cond(G))

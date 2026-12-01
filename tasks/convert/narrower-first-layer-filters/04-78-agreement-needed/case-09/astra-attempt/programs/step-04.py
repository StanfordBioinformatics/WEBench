# WHY: Analyze source and projected kernel Gram matrices and DC moments.
# These are weight-tensor products under an analytic metric, not activations.
import numpy as np
z=np.load("/work/source_weights.npz")
g=np.load("/work/spatial_geometry.npz")
fits=np.load("/work/prior_fits.npz")
w=z["conv1_w"].astype(float)
Q,coords,pad=g["Q"],g["coords"],g["pad"]
v=np.einsum("ac,ocij->oaij",Q,w).reshape(32,3,15)
I=np.flatnonzero(abs(coords[:,1])<=1)
N=256
f=np.fft.fftfreq(N); fy,fx=np.meshgrid(f,f,indexing="ij"); r2=fy*fy+fx*fx
dy=coords[:,0,None]-coords[None,:,0]; dx=coords[:,1,None]-coords[None,:,1]
p=fits["pad1_same"]; a,s=p[:2]; f0=np.exp(p[2])
ps=(r2+f0*f0)**(-a/2)*np.exp(-4*np.pi**2*s*s*r2)
cv=np.fft.ifft2(ps).real; cv/=cv[0,0]
R0=cv[dy%N,dx%N]
Ccol=np.diag([1,*np.exp(p[3:5])])
for padfrac in (0.,.25,1.):
    R=R0*((1-padfrac)+padfrac*pad)
    C=np.kron(Ccol,R)
    J=np.concatenate([I+15*c for c in range(3)])
    Ct=C[np.ix_(J,J)]
    V=v.reshape(32,45)
    U=np.linalg.solve(Ct,(V@C[:,J]).T).T
    G=V@C@V.T
    H=U@Ct@U.T
    ratios=np.sqrt(np.diag(G)/np.diag(H))
    Un=ratios[:,None]*U
    Hn=Un@Ct@Un.T
    ev=np.linalg.eigvalsh(G)[::-1]
    print("\npadding fraction:",padfrac)
    print("source Gram eigenvalues:",np.round(ev,5))
    print("Energy in top 5,10,15,20,24,27 eigenspaces:",
          np.round(np.cumsum(ev)[np.array([5,10,15,20,24,27])-1]/ev.sum(),5))
    print("Relative Gram error before/after individual norm restoration:",
          np.linalg.norm(H-G)/np.linalg.norm(G), np.linalg.norm(Hn-G)/np.linalg.norm(G))
    print("DC error RMS before/after norm restoration:",
          np.sqrt(np.mean((U.reshape(32,3,9).sum(2)-v.sum(2))**2)),
          np.sqrt(np.mean((Un.reshape(32,3,9).sum(2)-v.sum(2))**2)))
    for ch in (0,8,10,14,18,22,30):
        sc=G[ch]/np.sqrt(G[ch,ch]*np.diag(G))
        pc=H[ch]/np.sqrt(H[ch,ch]*np.diag(H))
        inds=np.argsort(np.abs(pc-sc))[-4:][::-1]
        print("filter",ch,"gain",round(ratios[ch],3),
              "largest correlation changes:",
              [(int(i),round(sc[i],3),round(pc[i],3)) for i in inds])
print("Filter 30 in orthonormal colour basis:")
print(np.round(v[30].reshape(3,3,5),3))
print("Filter 22 in orthonormal colour basis:")
print(np.round(v[22].reshape(3,3,5),3))

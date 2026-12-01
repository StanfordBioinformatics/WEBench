# WHY: Test sensitivity of weight spectral energies to analytic prior choices.
# These are quadratic forms of kernels, not activations or network outputs.
import numpy as np
a=np.load("/work/projection_analysis.npz")
wu=a["wu"]; pos=a["pos"]; ix=a["ix"]
N=256
fy,fx=np.meshgrid(np.fft.fftfreq(N),np.fft.fftfreq(N),indexing="ij")
d=pos[:,None,:]-pos[None,:,:]
c2energy=np.sum(np.array(W["conv2_w"])**2,axis=(0,2,3))
for alpha in [2.0,2.2,2.4,2.6,2.8,3.0,3.2]:
    Cs=[]; Ts=[]
    for al in [alpha,alpha+.6,alpha+.6]:
        S=(fx*fx+fy*fy+(1/64)**2)**(-al/2)
        c=np.fft.ifft2(S).real; c/=c[0,0]
        C=c[d[:,:,0]%N,d[:,:,1]%N]; A=C[np.ix_(ix,ix)]
        T=np.linalg.solve(A,C[ix,:])
        q=np.linalg.solve(A,np.ones(9)); q/=q.sum()
        T+=q[:,None]*(1-T.sum(axis=0))[None,:]
        Cs.append(C); Ts.append(T)
    Cs=np.array(Cs); Ts=np.array(Ts)
    v=np.einsum("kij,okj->oki",Ts,wu)
    E=np.einsum("oki,kij,okj,k->o",wu,Cs,wu,[2.8,.1,.1])
    Et=np.einsum("oki,kij,okj,k->o",v,Cs[:,ix][:,:,ix],v,[2.8,.1,.1])
    print("slope",alpha,"energy mean/min/max",np.round([E.mean(),E.min(),E.max()],4),
          "log-energy std",round(np.std(np.log(E)),4),
          "log-energy/conv2-channel-energy std",round(np.std(np.log(E/c2energy)),4),
          "projection energy retained",round(Et.sum()/E.sum(),4))
    print(" energies:",np.round(E,3))

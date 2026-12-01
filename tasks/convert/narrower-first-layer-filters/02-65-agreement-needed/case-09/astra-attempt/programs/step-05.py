# WHY: Compare covariance-weighted kernel Gram matrices; this is entirely a weight-tensor calculation.
import numpy as np
A=np.load("/work/projection_design.npz")
w=A["original"]; u=A["energy_matched"]; S=A["spatial"]; C=A["color"]; sel=A["sel"]
T=S[np.ix_(sel,sel)]
def gram(a,b,V):
    return np.einsum("oci,cd,ij,pdj->op",a,C,V,b)
K=gram(w,w,S); H=gram(u,u,T)
sd=np.sqrt(np.diag(K))
R=K/sd[:,None]/sd[None,:]
Q=H/sd[:,None]/sd[None,:]
delta=Q-R
pairs=sorted([(abs(delta[i,j]),i,j,R[i,j],Q[i,j]) for i in range(32) for j in range(i)],reverse=True)
print("Mean absolute off-diagonal correlation change",np.sum(abs(delta))/(32*31))
print("Largest correlation changes: magnitude, filters, source, target")
for row in pairs[:15]: print(tuple(round(float(x),4) if k in (0,3,4) else x for k,x in enumerate(row)))
print("Correlation submatrices for high-frequency filters [8,10,18,22,30]:")
ix=[8,10,18,22,30]
print("source",np.round(R[np.ix_(ix,ix)],3))
print("target",np.round(Q[np.ix_(ix,ix)],3))
print("Source Gram eigenvalues",np.round(np.linalg.eigvalsh(K),5))
print("Target Gram eigenvalues",np.round(np.linalg.eigvalsh(H),5))
# Compare projection robustness against modest, predeclared spatial-prior changes.
F=np.load("/work/prior_fit.npz"); pars=F["params"]; pos=F["positions"]; mask=F["mask"]
N=256; om=2*np.pi*np.fft.fftfreq(N); oy,ox=np.meshgrid(om,om,indexing="ij"); rr=ox*ox+oy*oy
ds=pos[:,None,:]-pos[None,:,:]
for da,db in [(-.2,-.1),(0,0),(.2,.1)]:
    p=(rr+np.exp(pars[2])**2)**(-(pars[0]+da)/2)*np.exp(-(pars[1]+db)**2*rr)
    c=np.fft.ifft2(p).real; c/=c[0,0]
    V=c[ds[:,:,0]%N,ds[:,:,1]%N]*mask
    e=w.copy(); e[:,:,sel]-=u
    src=np.diag(gram(w,w,V)); tar=np.diag(gram(u,u,V[np.ix_(sel,sel)]))
    err=np.diag(gram(e,e,V))
    print("prior shifts",da,db,
          "median target/source energy",round(np.median(tar/src),4),
          "relative error mean",round(np.mean(err/src),4),
          "texture30 energy ratio",round(tar[30]/src[30],4))

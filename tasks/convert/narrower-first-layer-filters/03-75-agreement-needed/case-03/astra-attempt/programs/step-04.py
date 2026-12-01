# WHY: Select an analytic kernel metric using a weight-only scale-balancing objective.
# No inputs, outputs, activations, or EXECUTE results enter this calculation.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; w2=z["conv2_w"]
Q=np.load("/work/colour_basis.npy")
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
out2=np.sum(w2*w2,axis=(0,2,3))
pts=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=pts[:,None,:]-pts[None,:,:]
N=256
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
# Pre-compute filter autocorrelations so each objective uses coefficient products only.
ac=np.zeros((32,3,N,N))
for i in range(15):
    for j in range(15):
        ac[:,:,d[i,j,0]%N,d[i,j,1]%N]+=a[:,:,i]*a[:,:,j]
spec_ac=np.fft.fft2(ac,axes=(-2,-1)).real
def energies(p,chroma_extra):
    alpha,sigma,lk,lc1,lc2=p
    k=np.exp(lk)
    s=(k*k+r2)**(-alpha/2)*np.exp(-sigma*sigma*r2)
    sc=(k*k+r2)**(-(alpha+chroma_extra)/2)*np.exp(-sigma*sigma*r2)
    e=np.empty((32,3))
    e[:,0]=np.sum(spec_ac[:,0]*s,axis=(1,2))/s.sum()
    e[:,1:]=np.sum(spec_ac[:,1:]*sc,axis=(2,3))/sc.sum()
    return e@np.array([1,np.exp(lc1),np.exp(lc2)])
p0=np.array([2.3,0.4,np.log(.06),np.log(.06),np.log(.02)])
lo=np.array([1.5,.1,np.log(.025),np.log(.005),np.log(.002)])
hi=np.array([3.2,.9,np.log(.2),np.log(.3),np.log(.12)])
results=[]
for ref_name,ref in [("equal",np.ones(32)),("outgoing",out2),("balanced",out2+.333)]:
    for extra in [0.,.4]:
        def residual(p):
            e=energies(p,extra)
            r=np.log(e/ref); r-=r.mean()
            # Weak regularity penalties avoid an underdetermined extreme spectrum.
            prior=.08*np.array([(p[0]-2.3)/.5,(p[1]-.4)/.25,
                                (p[2]-np.log(.06))/.7])
            return np.r_[r,prior]
        fit=least_squares(residual,p0,bounds=(lo,hi),loss="soft_l1",f_scale=.2,
                          max_nfev=150,ftol=1e-9,xtol=1e-9,gtol=1e-8)
        p=fit.x
        rr=np.log(energies(p,extra)/ref); rr-=rr.mean()
        print(ref_name,"chroma slope increment",extra,
              "alpha,sigma,kappa,c1,c2=",np.round(np.r_[p[:2],np.exp(p[2:])],4),
              "log-norm residual sd=",round(rr.std(),4))
        results.append((ref_name,extra,p,rr.std()))
np.savez("/work/metric_diagnostics.npz",
         names=np.array([r[0] for r in results]),
         extras=np.array([r[1] for r in results]),
         params=np.array([r[2] for r in results]),
         residual_sd=np.array([r[3] for r in results]))

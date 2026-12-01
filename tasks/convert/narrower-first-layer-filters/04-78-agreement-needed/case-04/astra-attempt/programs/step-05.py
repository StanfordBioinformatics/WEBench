# WHY: Assess uncertainty in the weight-derived metric, including exact padding
# counts. All optimization targets are norms of supplied weight tensors.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/source_weights.npz")
g=np.load("/work/geometry.npz")
old=np.load("/work/metric_diagnostics.npz")
w=d["conv1_w"].reshape(32,3,15)
b=d["conv1_b"]
pos=g["positions"]; pair=g["pair"]; mm=g["meanmask"]
dcm=(w*mm).sum(2)
meanfit=np.linalg.lstsq(np.column_stack([np.ones(32),-dcm]),b,rcond=None)[0]
mu=meanfit[1:]
print("Padding-aware bias offset / implied RGB mean:",meanfit)
v2=np.sum(d["conv2_w"]**2,axis=(0,2,3))
logv=np.log(v2); logv-=logv.mean()
N=128
f=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(f,f,indexing="ij")
r2=xx*xx+yy*yy
delta=pos[:,None]-pos[None,:]
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float).T
U/=np.linalg.norm(U,axis=0)
def decode(t,blur):
    spec=(r2+np.exp(2*t[1]))**(-t[0]/2)*np.exp(-blur*r2)
    ac=np.fft.ifft2(spec).real; ac/=ac[0,0]
    S=ac[delta[:,:,0]%N,delta[:,:,1]%N]
    L=np.array([[np.exp(t[2]),0,0],
                [t[5],np.exp(t[3]),0],
                [t[6],t[7],np.exp(t[4])]])
    C=U@L@L.T@U.T
    return S,C
def energy(t,blur,pad):
    S,C=decode(t,blur)
    en=np.einsum("acp,cd,pq,adq->a",w,C,S*((1-pad)+pad*pair),w)
    if pad:
        wm=np.einsum("acp,c->ap",w,mu)
        en+=pad*np.einsum("ap,pq,aq->a",wm,pair-np.outer(mm,mm),wm)
    return en
x0=np.array([3.45,np.log(.10),np.log(2.0),np.log(.4),np.log(.15),0,0,0])
lo=np.array([1.2,np.log(.008),-1.5,-4,-5,-1,-1,-.5])
hi=np.array([4.5,np.log(.6),1.5,1,.5,1,1,.5])
save={}
for pad in (0.,.5,1.):
    for q in (0.,.5,1.):
        for blur in (.05,.15):
            def res(t):
                reg=np.array([(t[0]-2.8)/4,(t[1]-np.log(.08))/6,
                              t[5],t[6],t[7]/.3])
                return np.r_[np.log(energy(t,blur,pad))-q*logv,.2*reg]
            opt=least_squares(res,x0,bounds=(lo,hi),max_nfev=400,
                              ftol=1e-9,xtol=1e-9,gtol=1e-9)
            S,C=decode(opt.x,blur)
            en=energy(opt.x,blur,pad)
            tag=f"pad{pad}_q{q}_blur{blur}"
            print(tag, "power",round(opt.x[0],4),"cut",round(np.exp(opt.x[1]),4),
                  "corr1",round(S[7,8],5),"corr2",round(S[7,9],5),
                  "log-norm RMS",round(float(np.sqrt(np.mean((np.log(en)-q*logv)**2))),5))
            save[tag+"_parameters"]=opt.x
            save[tag+"_spatial"]=S
            save[tag+"_colour"]=C
            save[tag+"_energy"]=en
np.savez("/work/metric_sensitivity.npz",**save)

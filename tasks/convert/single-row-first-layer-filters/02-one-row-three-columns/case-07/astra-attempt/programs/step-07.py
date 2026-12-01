# WHY: Account for padding in kernel quadratic forms and bias/DC relations; no image is evaluated.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
p=np.load("/work/projection_analysis.npz")
w,b=z["conv1_w"],z["conv1_b"]
C=m["color_basis"]; wc=p["wc"]; large=p["large"]; small=p["small"]
centers=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
def masks(pos):
    points=centers[:,None,:]+pos[None,:,:]
    return np.all((points>=0)&(points<64),axis=2).astype(float)
Vl,Vs=masks(large),masks(small)
pl,ps=Vl.mean(axis=0),Vs.mean(axis=0)
Pll=Vl.T@Vl/len(Vl); Pss=Vs.T@Vs/len(Vs); Pls=Vl.T@Vs/len(Vl)
dcvalid=np.einsum("ocp,p->oc",w.reshape(32,3,15),pl)
coef=np.linalg.lstsq(np.column_stack([-dcvalid,np.ones(32)]),b,rcond=None)[0]
mu=coef[:3]; muc=C@mu
wm=np.einsum("ocp,c->op",wc,muc)
meanvar=np.einsum("op,pq,oq->o",wm,Pll-np.outer(pl,pl),wm)
N=96
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
delta=large[:,None,:]-large[None,:,:]
def kernel(beta):
    S=(r2+(2*np.pi/64)**2)**(-beta/2)*np.exp(-.12*r2)
    S/=S.mean()
    return np.fft.ifft2(S).real
def values(par):
    cors=[kernel(par[0]),kernel(par[1])]
    E=[]
    for c in range(3):
        corr=cors[0 if c==0 else 1]
        Rc=corr[delta[:,:,0]%N,delta[:,:,1]%N]*Pll
        E.append(np.einsum("op,pq,oq->o",wc[:,c],Rc,wc[:,c]))
    return np.stack(E,axis=1)@np.exp(par[2:])+meanvar
def obj(par):
    v=values(par)
    return np.mean(np.log(v)**2)
start=np.r_[m["beta"],np.log(m["color_scale"])]
fit=minimize(obj,start,method="L-BFGS-B",
             bounds=[(1.5,4.5),(2,5.5),(-2,3),(-6,1),(-8,0)])
print("Padding-aware bias/DC coefficients:",coef)
print("Bias/DC residual rms:",np.sqrt(np.mean((b+dcvalid@mu-coef[3])**2)))
print("Padding-aware metric beta:",fit.x[:2],"color scales:",np.exp(fit.x[2:]))
print("Log-norm rms:",np.sqrt(fit.fun))
print("Per-filter squared metric norms:",np.round(values(fit.x),3))
print("Boundary mean contribution:",np.round(meanvar,3))
print("Luminance correlations:",np.round(kernel(fit.x[0])[0,:5],4))
np.savez("/work/padding_metric.npz",beta=fit.x[:2],color_scale=np.exp(fit.x[2:]),
         offset=mu,offset_color=muc,pl=pl,ps=ps,Pll=Pll,Pss=Pss,Pls=Pls,
         source_normsq=values(fit.x),meanvar=meanvar)

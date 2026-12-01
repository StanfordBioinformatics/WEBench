# WHY: Form a static two-layer kernel-error metric from conv2 weights, then
# compute a constrained first-layer projection. No inputs or activations are used.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/refined_metrics.npz")
d=np.load("/work/design_metric.npz")
w=np.asarray(W["conv1_w"],float).reshape(32,45)
v=np.asarray(W["conv2_w"],float)
Q=d["Q"];Qt=d["Qt"];inner=d["inner"];B=d["B"]
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
N=256;freq=2*np.pi*np.fft.fftfreq(N)
r2=freq[:,None]**2+freq[None,:]**2
autocorr=[]
for dy in range(-4,5):
    for dx in range(-2,3):
        y0=max(0,-dy);y1=min(5,5-dy)
        x0=max(0,-dx);x1=min(3,3-dx)
        a=v[:,:,y0:y1,x0:x1].transpose(0,2,3,1).reshape(-1,32)
        b=v[:,:,y0+dy:y1+dy,x0+dx:x1+dx].transpose(0,2,3,1).reshape(-1,32)
        autocorr.append((dy,dx,a.T@b))
H2=np.zeros((1440,1440))
for pars,C in zip(z["parameters"],z["C"]):
    alpha,blur,beta,cutoff=pars
    spec=(r2+cutoff**2)**(-alpha/2)*np.exp(-blur**2*r2)
    cov=np.fft.ifft2(spec).real;cov/=cov[0,0]
    hs=np.zeros((32,15,32,15))
    for dy,dx,G in autocorr:
        k=cov[(delta[:,:,0]-2*dy)%N,(delta[:,:,1]-2*dx)%N]
        hs+=np.einsum("ij,st->isjt",G,k)
    H2+=np.einsum("isjt,cd->icsjdt",hs,C).reshape(1440,1440)/len(z["C"])
H2=(H2+H2.T)/2
channel_energy=(v*v).sum(axis=(0,2,3))
H1=np.kron(np.diag(channel_energy),Q)
H=H1+0.5*H2
indices=np.concatenate([45*i+inner for i in range(32)])
Ht=H[np.ix_(indices,indices)]
rhs=H[indices,:]@w.ravel()
D=np.kron(np.eye(96),np.ones((9,1)))
wanted=w.reshape(32,3,15).sum(2).ravel()
sol=solve(Ht,np.column_stack([rhs,D]),assume_a="pos")
p=sol[:,0];U=sol[:,1:]
p+=U@solve(D.T@U,wanted-D.T@p,assume_a="pos")
p=p.reshape(32,27)
dc=(w.reshape(32,3,15).sum(2))@B.T
ac=p-dc
es=d["source_energy"]
edc=np.einsum("oi,ij,oj->o",dc,Qt,dc)
eac=np.einsum("oi,ij,oj->o",ac,Qt,ac)
scales=np.sqrt(np.maximum(es-edc,0)/eac)
pn=dc+scales[:,None]*ac

def metrics(pv):
    e=np.zeros_like(w);e[:,inner]=pv;e=w-e
    r=e.ravel()
    per=np.einsum("oi,ij,oj->o",e,Q,e)/es
    return np.array([per.mean(),r@H1@r,r@H2@r,r@H@r])
base=np.load("/work/dc_and_norm.npz")["conv1_w"].reshape(32,27)
print("Metrics: mean relative error, first-layer weighted error, composed error, combined error")
for name,pv in [("DC/norm baseline",base),("composed projection",p),
                ("composed DC/norm",pn)]:
    print(name,metrics(pv))
change=pn-base
print("Per-filter relative squared change from baseline:",
      np.einsum("oi,ij,oj->o",change,Qt,change)/es)
print("DC max error:",np.max(np.abs(pn.reshape(32,3,9).sum(2)-wanted.reshape(32,3))))
bv=np.asarray(W["conv1_b"])+w@d["meanfull"]-pn@d["meantarget"]
np.savez("/work/downstream_aware.npz",conv1_w=pn.reshape(32,3,3,3),
         conv1_b=bv.astype(np.float64))
np.savez("/work/composition_metric.npz",H1=H1,H2=H2,H=H,Ht=Ht,indices=indices,
         rhs=rhs,D=D,wanted=wanted)

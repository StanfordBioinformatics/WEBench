# WHY: Construct all candidates from weights and input summaries, before any behavioral measurements.
import numpy as np, json
from pathlib import Path
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summary.npz")
w,m,l,d1,d2 = (s[k] for k in ["W","M","L","D1","D2"])
mean,cov = t["mean"],t["cov"]
trace = np.trace(cov)
def normalize(c):
    return c * trace / np.trace(c)
cdec = normalize(d2 @ d2.T)
ctan = normalize(d2 @ (d1 @ d1.T + np.diag(np.sum(d1*d1,axis=1))) @ d2.T)
coords = np.array([(i,j) for i in range(8) for j in range(8)])
delta = coords[:,None,:] - coords[None,:,:]
kernel = np.exp(-0.5*((delta[:,:,0]/1.0)**2 + (delta[:,:,1]/0.75)**2))
var = 0.65*np.diag(cov) + 0.35*np.diag(cdec)
clocal = normalize(np.sqrt(var[:,None]*var[None,:]) * kernel)

def shift(dy,dx):
    a = np.zeros((64,64))
    for i in range(8):
        for j in range(8):
            yy,xx = i-dy,j-dx
            y0,x0 = int(np.floor(yy)),int(np.floor(xx))
            for y in [y0,y0+1]:
                for x in [x0,x0+1]:
                    if 0 <= y < 8 and 0 <= x < 8:
                        a[8*i+j,8*y+x] += max(0,1-abs(y-yy))*max(0,1-abs(x-xx))
    # Do not invent substantial activity in the consistently empty left border.
    a[np.arange(0,64,8),:] = 0
    return a
caug = np.zeros((64,64))
for dy in [-0.35,0,0.35]:
    for dx in [-0.25,0,0.25]:
        q = shift(dy,dx)
        dm = q@mean-mean
        caug += (q@cov@q.T + np.outer(dm,dm))/9
caug = normalize(caug)
covariances = {
    "dec": cdec,
    "tan": .75*ctan+.25*cdec,
    "hybrid": .35*cov+.65*cdec,
    "mixed": .35*cov+.45*cdec+.20*clocal,
    "aug": .50*caug+.25*cdec+.25*clocal,
    "local": .25*cov+.75*clocal,
}
g = m.T@m + l.T@l
gd = np.diag(np.diag(g))
def roots(a):
    ev,q = np.linalg.eigh((a+a.T)/2)
    ev = np.maximum(ev, max(ev.max()*1e-12,1e-15))
    return (q*np.sqrt(ev))@q.T, (q/np.sqrt(ev))@q.T
manifest=[]
for cname,c in covariances.items():
    c = c + 1e-5*trace/64*np.eye(64)
    cr,ci = roots(c)
    for rho in [0,1,4]:
        hr,hi = roots(gd+rho*g)
        a = hr@w@cr
        y = hr@w@mean
        q = y/np.linalg.norm(y)
        row = q@a
        residual = a-np.outer(q,row)
        u,sv,vt = np.linalg.svd(residual,full_matrices=False)
        uu = np.column_stack([q,u[:,:31]*np.sqrt(sv[:31])])
        vv = np.vstack([row,np.sqrt(sv[:31,None])*vt[:31]])
        U,V = hi@uu, vv@ci
        # Balance each factor pair without changing its product.
        balance = np.sqrt(np.linalg.norm(V,axis=1)/np.linalg.norm(U,axis=0))
        U *= balance[None,:]
        V /= balance[:,None]
        name=f"{cname}_r{rho}"
        path=f"/work/{name}.npz"
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        err=w-U@V
        meanerr=np.linalg.norm(err@mean)
        obj=np.linalg.norm(hr@err@cr)**2
        print(name,"mean-preservation error",f"{meanerr:.3g}",
              "weighted error",f"{obj:.5g}","factor max",max(abs(U).max(),abs(V).max()))
        manifest.append({"name":name,"path":path,"covariance":cname,"rho":rho})
with open("/work/candidates.json","w") as f: json.dump(manifest,f)
np.savez("/work/covariance_proxies.npz",**covariances)
# Fixed evaluation inputs; these are not used to fit any candidate.
x=s["X_cal"]
shifted=np.empty_like(x)
for i in range(16):
    dy = [-.35,.35,0,0][i%4]
    dx = [0,0,-.25,.25][i%4]
    shifted[i]=np.clip(shift(dy,dx)@x[i],0,1)
np.save("/work/cal_shifted.npy",shifted)
# Further, fixed small pixel perturbations for a final robustness comparison.
rng=np.random.default_rng(202601)
noise=rng.normal(size=x.shape)*0.055
noise[:,np.arange(0,64,8)]=0
perturbed=np.clip(x+noise,0,1)
np.save("/work/cal_perturbed.npy",perturbed)

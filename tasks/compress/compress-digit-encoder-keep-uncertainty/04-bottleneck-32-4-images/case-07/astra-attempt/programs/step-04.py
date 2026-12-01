# WHY: Finish the previously specified exact-mean design and save its weight-only construction metrics.
import numpy as np, json
from scipy.linalg import eigh
z=np.load('/work/source_weights.npz')
w,m,l,d1,e1,d2,x=[z[k] for k in ['W','M','L','D1','e1','D2','X_cal']]
mean=x.mean(0); cc=(x-mean).T@(x-mean)/len(x); mm=np.outer(mean,mean)
gram=d2@d2.T
f=np.column_stack([d1,e1]); norm=np.linalg.norm(f,axis=1)
rho=np.clip((f@f.T)/np.outer(norm,norm),-1,1)
kernel=np.outer(norm,norm)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)/(2*np.pi)
arc=d2@kernel@d2.T
gram*=5/np.trace(gram); arc*=5/np.trace(arc)
diag=np.diag(np.diag(gram)); floor=1e-5*np.eye(64)
Cpix=mm+diag+floor; Ccal=mm+.5*cc+.5*diag+floor
Cgram=mm+gram+floor; Carc=mm+.9*arc+.1*diag+floor
Chyb=mm+.65*arc+.25*cc+.1*diag+floor
head=m.T@m+l.T@l; hd=np.diag(np.diag(head))
Hdiag=hd+1e-5*np.eye(128)
Hfull=.5*head+.5*hd+1e-5*np.eye(128)
Hstrong=.85*head+.15*hd+1e-5*np.eye(128)
def root(A):
    s,q=eigh((A+A.T)/2); s=np.maximum(s,1e-12)
    return (q*np.sqrt(s))@q.T,(q/np.sqrt(s))@q.T
hs,hi=root(Hfull); cs,ci=root(Carc)
t=ci@mean; t/=np.linalg.norm(t); P=np.eye(64)-np.outer(t,t)
B=hs@w@cs
p,s,qt=np.linalg.svd(B@P,full_matrices=False)
u=np.column_stack([hi@(B@t),hi@p[:,:31]*np.sqrt(s[:31])])
v=np.vstack([t@ci,(np.sqrt(s[:31])[:,None]*qt[:31])@P@ci])
np.savez('/work/arc_exactmean.npz',U=u,V=v)
print('Exact-mean constraint residual:',np.linalg.norm((w-u@v)@mean))
print('Weight objective:',np.linalg.norm(hs@(w-u@v)@cs)**2)
np.savez('/work/design_metrics.npz',Cpix=Cpix,Ccal=Ccal,Cgram=Cgram,Carc=Carc,Chyb=Chyb,
         Hdiag=Hdiag,Hfull=Hfull,Hstrong=Hstrong,arc=arc,gram=gram,mean=mean,cc=cc)
np.save('/work/calibration.npy',x)
names=['plain','pixel','moment','gram','arc','arc_diag','arc_full','arc_strong',
       'hybrid','hybrid_kernel','arc_kernel','arc_exactmean']
with open('/work/designs.json','w') as f: json.dump(names,f,indent=2)
print('Arc metric diagonal:\n',np.diag(arc).reshape(8,8))

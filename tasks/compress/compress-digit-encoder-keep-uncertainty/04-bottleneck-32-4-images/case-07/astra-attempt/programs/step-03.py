# WHY: Construct rank-32 candidates by stated weight/statistic-only low-rank approximations.
import numpy as np, json
from scipy.linalg import eigh
z=np.load('/work/source_weights.npz')
w,m,l,d1,e1,d2,x=[z[k] for k in ['W','M','L','D1','e1','D2','X_cal']]
n,r=128,32
mean=x.mean(0)
cc=(x-mean).T@(x-mean)/len(x)
mm=np.outer(mean,mean)
gram=d2@d2.T
# A centered arc-cosine kernel applied to decoder weight rows.
f=np.column_stack([d1,e1])
norm=np.linalg.norm(f,axis=1)
rho=np.clip((f@f.T)/np.outer(norm,norm),-1,1)
kernel=np.outer(norm,norm)*(np.sqrt(np.maximum(0,1-rho*rho))+
              (np.pi-np.arccos(rho))*rho-1)/(2*np.pi)
arc=d2@kernel@d2.T
target_trace=5.0
gram*=target_trace/np.trace(gram)
arc*=target_trace/np.trace(arc)
diag=np.diag(np.diag(gram))
# Small full-rank floors make every transform invertible.
floor=1e-5*np.eye(64)
Cpix=mm+diag+floor
Ccal=mm+0.5*cc+0.5*diag+floor
Cgram=mm+gram+floor
Carc=mm+0.9*arc+0.1*diag+floor
Chyb=mm+0.65*arc+0.25*cc+0.1*diag+floor
head=m.T@m+l.T@l
hd=np.diag(np.diag(head))
Hdiag=hd+1e-5*np.eye(128)
Hfull=.5*head+.5*hd+1e-5*np.eye(128)
Hstrong=.85*head+.15*hd+1e-5*np.eye(128)
def kernel_metric(C):
    g=w@C@w.T
    ns=np.sqrt(np.diag(g))
    corr=np.clip(g/np.outer(ns,ns),-1,1)
    gate=.25+np.arcsin(corr)/(2*np.pi)
    return head*gate+1e-5*np.eye(128)
def root(A):
    s,q=eigh((A+A.T)/2)
    s=np.maximum(s,1e-12)
    return (q*np.sqrt(s))@q.T,(q/np.sqrt(s))@q.T
designs={}
def build(name,H,C,exact_mean=False):
    hs,hi=root(H); cs,ci=root(C)
    if not exact_mean:
        p,s,qt=np.linalg.svd(hs@w@cs,full_matrices=False)
        u=hi@p[:,:r]*np.sqrt(s[:r])
        v=np.sqrt(s[:r])[:,None]*qt[:r]@ci
    else:
        # Preserve W times the supplied mean exactly; use 31 other dimensions.
        t=ci@mean; t=t/np.linalg.norm(t)
        P=np.eye(64)-np.outer(t,t)
        B=hs@w@cs
        p,s,qt=np.linalg.svd(B@P,full_matrices=False)
        u=np.column_stack([hi@(B@t),hi@p[:,:r-1]*np.sqrt(s[:r-1])])
        v=np.row_stack([t@ci,(np.sqrt(s[:r-1])[:,None]*qt[:r-1])@P@ci])
    np.savez('/work/'+name+'.npz',U=u.astype(np.float64),V=v.astype(np.float64))
    delta=w-u@v
    loss=np.linalg.norm(hs@delta@cs)**2
    designs[name]={'weight_objective':float(loss),'relative_weight_objective':float(loss/np.linalg.norm(hs@w@cs)**2),
                   'mean_preserved':exact_mean}
    print(name,designs[name])
I=np.eye(128)
build('plain',I,np.eye(64))
build('pixel',I,Cpix)
build('moment',I,Ccal)
build('gram',I,Cgram)
build('arc',I,Carc)
build('arc_diag',Hdiag,Carc)
build('arc_full',Hfull,Carc)
build('arc_strong',Hstrong,Carc)
build('hybrid',Hfull,Chyb)
build('hybrid_kernel',kernel_metric(Chyb),Chyb)
build('arc_kernel',kernel_metric(Carc),Carc)
build('arc_exactmean',Hfull,Carc,True)
np.savez('/work/design_metrics.npz',Cpix=Cpix,Ccal=Ccal,Cgram=Cgram,Carc=Carc,Chyb=Chyb,
         Hdiag=Hdiag,Hfull=Hfull,Hstrong=Hstrong,arc=arc,gram=gram,mean=mean,cc=cc)
np.save('/work/calibration.npy',x)
with open('/work/designs.json','w') as f: json.dump(designs,f,indent=2)
print('Arc metric diagonal:\n',np.diag(arc).reshape(8,8))

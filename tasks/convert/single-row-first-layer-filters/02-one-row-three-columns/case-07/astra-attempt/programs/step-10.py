# WHY: Build the final first layer using only kernel metrics, kernel products, and supplied biases.
import numpy as np
from scipy.optimize import minimize

z=np.load("/work/source_weights.npz")
ma=np.load("/work/metric_analysis.npz")
pm=np.load("/work/padding_metric.npz")
pa=np.load("/work/projection_analysis.npz")
oldprod=np.load("/work/product_analysis.npz")
C=ma["color_basis"]
w=z["conv1_w"]; b=z["conv1_b"]; v=z["conv2_w"]
wc=np.einsum("ac,ocuv->oauv",C,w).reshape(32,45)
large,small=pa["large"],pa["small"]
N=96
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
corr=[]
for c in range(3):
    beta=pm["beta"][0 if c==0 else 1]
    S=(r2+(2*np.pi/64)**2)**(-beta/2)*np.exp(-.12*r2)
    S*=pm["color_scale"][c]/S.mean()
    corr.append(np.fft.ifft2(S).real)

def stationary(c,a,b):
    delta=a[:,None,:]-b[None,:,:]
    return corr[c][delta[:,:,0]%N,delta[:,:,1]%N]

def padded_metric(a,b,pair,pa,pb):
    na,nb=len(a),len(b)
    out=np.zeros((3*na,3*nb))
    boundary=pair-np.outer(pa,pb)
    mu=pm["offset_color"]
    for c in range(3):
        for d in range(3):
            block=mu[c]*mu[d]*boundary
            if c==d:
                block=block+stationary(c,a,b)*pair
            out[c*na:(c+1)*na,d*nb:(d+1)*nb]=block
    return out

R=padded_metric(large,large,pm["Pll"],pm["pl"],pm["pl"])
T=padded_metric(small,small,pm["Pss"],pm["ps"],pm["ps"])
U=padded_metric(large,small,pm["Pls"],pm["pl"],pm["ps"])
J=np.kron(np.eye(3),np.ones((1,3)))
dc=wc.reshape(32,3,15).sum(axis=2)
TiJ=np.linalg.solve(T,J.T)
dcmap=np.linalg.solve(J@TiJ,TiJ.T)
base=dc@dcmap
uncon=np.linalg.solve(T,(wc@U).T).T
proj=uncon+(dc-uncon@J.T)@dcmap
raw=np.kron(np.eye(3),np.array([[-1.,1.],[0.,-2.],[1.,1.]]))
ev,evec=np.linalg.eigh(raw.T@T@raw)
Q=raw@evec@np.diag(1/np.sqrt(ev))@evec.T
G=wc@R@wc.T
Gbase=base@T@base.T
radsq=np.diag(G-Gbase).copy()
assert np.all(radsq>0)
radius=np.sqrt(radsq)
u0=(proj-base)@T@Q
u0*= (radius/np.linalg.norm(u0,axis=1))[:,None]
ge,gv=np.linalg.eigh(G-Gbase)
idx=np.argsort(ge)[::-1][:6]
F=gv[:,idx]*np.sqrt(np.maximum(ge[idx],0))
left,_,right=np.linalg.svd(F.T@u0)
ug=F@(left@right)
ug*= (radius/np.linalg.norm(ug,axis=1))[:,None]

# Compose conv2 and conv1 kernels algebraically.
pos=np.array([(y,x) for y in range(-5,6) for x in range(-4,5)])
M=np.zeros((64,11,9,32,3))
for a in range(5):
    for q in range(3):
        for t in range(3):
            M[:,2*(a-2)+5,2*(q-1)+(t-1)+4,:,t]+=v[:,:,a,q]
M=M.reshape(64,99,96)
source=np.zeros((3,64,11,9))
wcgrid=wc.reshape(32,3,3,5)
for a in range(5):
    for q in range(3):
        for u in range(3):
            for t in range(5):
                source[:,:,2*(a-2)+(u-1)+5,2*(q-1)+(t-2)+4] += (
                    v[:,:,a,q]@wcgrid[:,:,u,t]).T
source=source.reshape(3,64,99)
Hcomp=[];gcomp=[];ccomp=[]
for c in range(3):
    K=stationary(c,pos,pos)
    Hcomp.append(np.einsum("opi,opj->ij",M,K@M,optimize=True))
    gcomp.append(np.einsum("opi,op->i",M,source[c]@K,optimize=True))
    ccomp.append(np.einsum("op,pq,oq->",source[c],K,source[c]))
Hcomp=np.array(Hcomp);gcomp=np.array(gcomp);ccomp=np.array(ccomp)
d=np.sum(v*v,axis=(0,2,3))
cross=wc@U
clocal=float(np.sum(d*np.diag(G)))
Csum=clocal+ccomp.sum()
Gnorm=float(np.sum(G*G))
crop=wc.reshape(32,3,3,5)[:,:,1,1:4].reshape(32,9)
source_l2=float(np.sum(d[:,None]*wc*wc))
ridge=0.02*clocal/source_l2
lam=.25

def coefficients(v):
    vn=np.linalg.norm(v,axis=1,keepdims=True)
    unit=v/vn
    u=unit*radius[:,None]
    return base+u@Q.T,unit,vn

def objective(vflat):
    vv=vflat.reshape(32,6)
    a,unit,vn=coefficients(vv)
    aa=a.reshape(32,3,3)
    loss=clocal+np.sum(d[:,None]*(a@T)*a)-2*np.sum(d[:,None]*cross*a)
    grad=2*d[:,None]*(a@T-cross)
    grad3=grad.reshape(32,3,3)
    for c in range(3):
        ac=aa[:,c].ravel()
        loss+=ac@Hcomp[c]@ac-2*gcomp[c]@ac+ccomp[c]
        grad3[:,c]+=2*(Hcomp[c]@ac-gcomp[c]).reshape(32,3)
    diff=a-crop
    loss+=ridge*np.sum(d[:,None]*diff*diff)
    grad+=2*ridge*d[:,None]*diff
    loss/=Csum
    grad/=Csum
    Gt=a@T@a.T
    D=Gt-G
    loss+=lam*np.sum(D*D)/Gnorm
    grad+=4*lam/Gnorm*(D@a@T)
    grad_u=grad@Q
    grad_v=radius[:,None]/vn*(grad_u-unit*np.sum(grad_u*unit,axis=1,keepdims=True))
    return float(loss),grad_v.ravel()

best=None
for label,start in [("local",u0),("gram",ug)]:
    res=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":2200,"ftol":1e-13,"gtol":2e-9,"maxls":50})
    print("Start",label,"success",res.success,"iterations",res.nit,"objective",res.fun)
    if best is None or res.fun<best.fun: best=res
a,_,_=coefficients(best.x.reshape(32,6))
wrgb=np.einsum("ac,oap->ocp",C,a.reshape(32,3,3)).reshape(32,3,1,3)
mean_source=wc.reshape(32,3,15)@pm["pl"]
mean_target=a.reshape(32,3,3)@pm["ps"]
bnew=b+(mean_source-mean_target)@pm["offset_color"]
np.savez("/work/answer.npz",conv1_w=np.asarray(wrgb,dtype=np.float64),
         conv1_b=np.asarray(bnew,dtype=np.float64))
np.savez("/work/final_design_analysis.npz",R=R,T=T,U=U,Q=Q,base=base,
         target_color=a,source_gram=G,ridge=ridge,gram_penalty=lam,
         norm_target=radius**2+np.diag(Gbase),objective=best.fun)

Gt=a@T@a.T
localerr=clocal+np.sum(d[:,None]*(a@T)*a)-2*np.sum(d[:,None]*cross*a)
ep=0.
for c in range(3):
    ac=a.reshape(32,3,3)[:,c].ravel()
    ep+=ac@Hcomp[c]@ac-2*gcomp[c]@ac+ccomp[c]
print("Ridge coefficient:",ridge)
print("Weighted local kernel relative error:",np.sqrt(localerr/clocal))
print("Composite kernel relative error:",np.sqrt(ep/ccomp.sum()))
print("Kernel Gram relative error:",np.linalg.norm(Gt-G)/np.sqrt(Gnorm))
print("Max norm-squared discrepancy:",np.max(np.abs(np.diag(Gt-G))))
print("Max RGB DC-sum discrepancy:",np.max(np.abs(wrgb.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("Weight total L2/max magnitude:",np.linalg.norm(wrgb),np.max(np.abs(wrgb)))
print("Bias adjustment range:",np.min(bnew-b),np.max(bnew-b))
print("Wrote /work/answer.npz")

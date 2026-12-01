# WHY: Implement and verify gradients for a weight-tensor compression objective.
# The objective contracts parameter tensors; it never evaluates the network on inputs.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
S=np.load("/work/source_weights.npz")
G=np.load("/work/geometry.npz")
F=S["fc1_w"].astype(float)
V=S["conv6_w"].astype(float).reshape(128,-1)
V/=np.sqrt(S["bn6_var"].astype(float)+1e-5)[:,None]
raw=V@V.T
raw/=np.sqrt(np.diag(raw)[:,None]*np.diag(raw)[None,:])
up=G["M"].copy()
up/=np.sqrt(np.diag(up)[:,None]*np.diag(up)[None,:])
R=.2*raw+.8*up
eig,E=np.linalg.eigh(R)
order=np.argsort(eig)[::-1]
eig=eig[order]; E=E[:,order]
DIM=64
U=E[:,:DIM]*np.sqrt(eig[:DIM])
Q0=S["fc2_w"].astype(float).T@S["fc2_w"].astype(float)
Q=.75*np.eye(128)+.25*Q0/(np.trace(Q0)/128)
L=np.linalg.cholesky(Q).T
FT=L@F
N=8
CT=G["coeff"][:N+1]
RIDGE=.002
FF=FT.T@FT
CONST=sum(np.sum(FF*(CT[n,:,None]*CT[n,None,:])*(R**n)) for n in range(1,N+1))
def coeff(t):
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    cs=[ph+t*ndtr(t),ndtr(t)]
    ds=[ndtr(t),ph]
    for n in range(2,N+1):
        cs.append(ph*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)))
        ds.append(ph*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n)))
    return np.array(cs),np.array(ds)
def unpack(x):
    z=x[:24*DIM].reshape(24,DIM)
    norms=np.linalg.norm(z,axis=1,keepdims=True)
    return z/np.maximum(norms,1e-12),x[24*DIM:],norms
def kernels(z,t):
    cs,ds=coeff(t)
    c=U@z.T; d=z@z.T
    kts=np.zeros((128,24)); kss=np.zeros((24,24))
    for n in range(1,N+1):
        kts+=(CT[n,:,None]*cs[n,None,:])*c**n
        kss+=(cs[n,:,None]*cs[n,None,:])*d**n
    return cs,ds,c,d,kts,kss
def objective(x,details=False):
    z,t,norms=unpack(x)
    cs,ds,c,d,kts,kss=kernels(z,t)
    fac=cho_factor(kss+RIDGE*np.eye(24),lower=True)
    rhs=FT@kts
    b=cho_solve(fac,rhs.T).T
    loss=CONST-np.sum(rhs*b)
    bb=b.T@b; fb=FT.T@b
    gz=np.zeros_like(z); gt=np.zeros(24)
    es=[]
    for n in range(1,N+1):
        a=bb*(cs[n,:,None]*cs[n,None,:])
        h=fb*(CT[n,:,None]*cs[n,None,:])
        gz+=2*n*((a*d**(n-1))@z-(h*c**(n-1)).T@U)
        gt+=2*ds[n]*((bb*d**n)@cs[n] - np.sum(fb*CT[n,:,None]*c**n,axis=0))
        if details:
            es.append(float(np.sum(FF*(CT[n,:,None]*CT[n,None,:])*R**n)
                            +np.sum(a*d**n)-2*np.sum(h*c**n)))
    gz=(gz-z*np.sum(z*gz,axis=1,keepdims=True))/norms
    grad=np.r_[gz.ravel(),gt]
    if details:
        br=cho_solve(fac,(F@kts).T).T
        return loss,es,br,z,t,kss
    return loss,grad
def save_candidate(x,path):
    loss,es,b,z,t,kss=objective(x,True)
    a=(z/np.sqrt(eig[:DIM]))@E[:,:DIM].T
    cw=(a@V).reshape(24,128,7,1)
    off=(S["conv6_b"].astype(float)-S["bn6_mean"])/np.sqrt(S["bn6_var"]+1e-5)
    cb=a@off+t
    fb=S["fc1_b"].astype(float)+F@CT[0]-b@coeff(t)[0][0]
    np.savez(path,conv6_w=cw.astype(np.float64),conv6_b=cb.astype(np.float64),
             fc1_w=b.astype(np.float64),fc1_b=fb.astype(np.float64))
    return {"loss":float(loss),"degrees":es,"fc_norm":float(np.linalg.norm(b)),
            "mix_norm":float(np.linalg.norm(a)),"threshold_range":[float(t.min()),float(t.max())],
            "kernel_eig_min":float(np.linalg.eigvalsh(kss).min())}
'''
open("/work/tensor_compress.py","w").write(code)
exec(code)
from scipy.linalg import svd
_,_,vt=svd((FT*CT[1][None,:])@U,full_matrices=False)
z=np.r_[vt[:12],-vt[:12]]
x=np.r_[z.ravel(), np.full(24,-.2)]
loss,grad=objective(x)
rng=np.random.default_rng(617)
idx=rng.choice(len(x),12,replace=False)
err=[]
for j in idx:
    xp=x.copy(); xm=x.copy(); xp[j]+=1e-5;xm[j]-=1e-5
    fd=(objective(xp)[0]-objective(xm)[0])/(2e-5)
    err.append(abs(fd-grad[j]))
print("Gradient max absolute discrepancy:",max(err))
print("Weight objective constant:",float(CONST))
print("Initial objective and degree errors:",objective(x,True)[:2])
print("Metric leading energies:",[(r,float(eig[:r].sum()/eig.sum())) for r in [12,24,32,48,64]])
np.save("/work/initial_spectral.npy",x)

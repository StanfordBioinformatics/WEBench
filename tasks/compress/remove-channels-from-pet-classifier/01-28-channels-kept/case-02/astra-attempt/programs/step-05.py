# WHY: Build upstream coefficient metrics by multiplying/convolving weight tensors, without applying a network to any input.
import numpy as np
from scipy.special import ndtr
from math import factorial
W=np.load('/work/source_weights.npz')
def folded(l):
    s=W[f'bn{l}_gamma']/np.sqrt(W[f'bn{l}_var']+1e-5)
    return W[f'conv{l}_w']*s[:,None,None,None]
F3=folded(3)
# Dilation-two coefficients followed by the average-pooling coefficient stencil.
P=np.zeros((96,64,6,6))
for i in range(3):
    for j in range(3):
        for di in range(2):
            for dj in range(2):
                P[:,:,2*i+di,2*j+dj]+=F3[:,:,i,j]/4
# Grouped residual coefficient product.
F4=folded(4)
R=np.zeros((96,64,10,10))
R[:,:,2:8,2:8]=P
for g in range(4):
    ids=slice(24*g,24*(g+1))
    for i in range(3):
        for j in range(3):
            add=(F4[ids,:,i,j]@P[ids].reshape(24,-1)).reshape(24,64,6,6)
            R[ids,:,2*i:2*i+6,2*j:2*j+6]+=add
F5=folded(5)
E=np.zeros((128,64,10,22))
for j in range(7):
    add=(F5[:,:,0,j]@R.reshape(96,-1)).reshape(128,64,10,10)
    E[:,:,:,2*j:2*j+10]+=add
en=np.linalg.norm(E.reshape(128,-1),axis=1)
Cdeep=[]
for d in range(7):
    if 2*d>=10:
        cd=np.zeros((128,128))
    else:
        left=E[:,:,2*d:,:].reshape(128,-1)
        right=E[:,:,:10-2*d,:].reshape(128,-1)
        cd=(left@right.T)/(en[:,None]*en[None,:])
    Cdeep.append(cd)
f=F5.reshape(128,-1)
fn=np.linalg.norm(f,axis=1)
Csimple=f@f.T/(fn[:,None]*fn[None,:])
for d in range(5):
    print('deep filter correlation lag',d,'diagonal quantiles',np.quantile(np.diag(Cdeep[d]),[0,.1,.5,.9,1]).round(4))
print('simple/deep offdiagonal correlation',np.corrcoef(Csimple[np.triu_indices(128,1)],Cdeep[0][np.triu_indices(128,1)])[0,1])
# Polynomial coefficients form a PSD, weight-derived channel metric.
g=W['bn5_gamma']; t=W['bn5_beta']/g
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
co=[None,ndtr(t)]
he0=np.ones_like(t); he1=-t
for r in range(2,9):
    if r==2: he=he0
    elif r==3: he=he1
    else:
        he=(-t)*he1-(r-3)*he0
        he0,he1=he1,he
    co.append(phi*he/np.sqrt(float(factorial(r))))
mean=g*(phi+t*ndtr(t))
second=g*g*((1+t*t)*ndtr(t)+t*phi)
var=second-mean*mean
def poly(C):
    out=np.zeros_like(C)
    for r in range(1,9):
        v=g*co[r]
        out+=v[:,None]*v[None,:]*C**r
    return out
simple=poly(Csimple)
deep=np.array([poly(c) for c in Cdeep])
for a in [simple,deep[0]]:
    a[np.diag_indices(128)]+=var-np.diag(a)
# Average the short and extended coefficient metrics.
cov=np.copy(deep)*.5
cov[0]+=.5*simple
A=np.load('/work/structure.npz')['A'].reshape(128,128,7)
offset=np.arange(-3,4)
metrics={}
for name,cv in [('independent',np.array([np.diag(var)]+[np.zeros((128,128))]*6)),
                ('short',np.array([simple]+[np.zeros((128,128))]*6)),
                ('extended',deep),('mixed',cov)]:
    G=np.zeros((128,128))
    for r in range(7):
        for s in range(7):
            d=r-s
            cc=cv[d] if d>=0 else cv[-d].T
            valid=(8-(max(0,int(offset[r]),int(offset[s]))-min(0,int(offset[r]),int(offset[s]))))/8
            G+=valid*(A[:,:,r]@cc@A[:,:,s].T)
    G=(G+G.T)/2
    n=np.sqrt(np.diag(G))
    corr=G/(n[:,None]*n[None,:])
    gam=W['bn6_gamma']
    Gnorm=corr*gam[:,None]*gam[None,:]
    metrics[name]=Gnorm
    nn=corr.copy(); np.fill_diagonal(nn,-2)
    ss=np.linalg.eigvalsh(Gnorm)[::-1]
    print(name,'nearest cosine',np.quantile(nn.max(1),[0,.1,.5,.9,1]).round(4))
    print(name,'spectrum',ss[:16].round(4),'last',ss[-3:].round(5))
    print(name,'raw metric diagonal scale',np.quantile(gam/n,[0,.1,.5,.9,1]).round(4))
np.savez('/work/metrics.npz',**metrics,mean5=mean,var5=var,cov5=cov)

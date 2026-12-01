# WHY: Define reusable weight-only projection, channel-selection, and coefficient-metric operations.
code = r'''
import numpy as np
from scipy.optimize import nnls

def dense_conv4(w):
    z=np.zeros((96,96,3,3))
    for g in range(4):
        z[24*g:24*(g+1),24*g:24*(g+1)]=w[24*g:24*(g+1)]
    return z

def coords(kh,kw,dilation=1,shift=0.):
    yy,xx=np.meshgrid((np.arange(kh)-kh//2)*dilation+shift,
                       (np.arange(kw)-kw//2)*dilation+shift,indexing="ij")
    return np.stack([yy.ravel(),xx.ravel()],1)

def frequency_basis(pos,N=32):
    om=2*np.pi*np.fft.fftfreq(N)
    fy,fx=np.meshgrid(om,om,indexing="ij")
    freq=np.stack([fy.ravel(),fx.ravel()],1)
    return np.exp(1j*freq@pos.T),freq

def spatial_metric(pos,sigma=1.,diff=None):
    E,freq=frequency_basis(pos)
    ps=np.exp(-sigma*sigma*np.sum(freq*freq,1))
    ps=.985*ps/ps.sum()+.015/len(ps)
    if diff is not None:
        ps=ps*(2-2*np.cos(freq[:,diff]))
    return (E.conj().T@(ps[:,None]*E)).real

def kernel_gram(w,Q,sigma=1.,dilation=1,diff=None):
    o,i,kh,kw=w.shape
    spatial=spatial_metric(coords(kh,kw,dilation),sigma,diff)
    f=w.reshape(o,i,kh*kw)
    return np.einsum("aip,ij,pq,bjq->ab",f,Q,spatial,f,optimize=True)

def project_kernel(w,sigma=1.,dilation=1,shift=0.,ridge=.02):
    o,i,kh,kw=w.shape
    old=coords(kh,kw,dilation)
    new=coords(3,3,1,shift)
    EO,freq=frequency_basis(old)
    EN,_=frequency_basis(new)
    ps=np.exp(-sigma*sigma*np.sum(freq*freq,1))
    ps=.985*ps/ps.sum()+.015/len(ps)
    G=(EN.conj().T@(ps[:,None]*EN)).real+ridge*np.eye(9)
    cross=(EN.conj().T@(ps[:,None]*EO)).real
    # Preserve each input/output channel pair's DC coefficient exactly.
    KKT=np.block([[G,np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
    T=np.linalg.solve(KKT,np.vstack([cross,np.ones((1,len(old)))]))[:9]
    return (w.reshape(-1,len(old))@T.T).reshape(o,i,3,3)

def dc(w,size,stride=1,dilation=1):
    kh,kw=w.shape[-2:]
    def frac(k):
        off=(np.arange(k)-k//2)*dilation
        centers=np.arange(0,size,stride)
        return np.mean((centers[:,None]+off>=0)&(centers[:,None]+off<size),axis=0)
    return np.einsum("oihw,h,w->oi",w,frac(kh),frac(kw))

def coefficient_cov(G,centers,std_factor=np.sqrt(np.pi-1),residual=False):
    diag=np.maximum(np.diag(G),1e-12)
    R=G/np.sqrt(diag[:,None]*diag[None,:])
    R=np.clip(R,-1,1)
    if residual:
        R=.85*R+.10*R*R+.05*np.eye(len(R))
    else:
        R=.65*R+.20*R*R+.15*np.eye(len(R))
    std=std_factor*np.asarray(centers)
    return R*std[:,None]*std[None,:]

def select_dictionary(G,k,importance=None,max_terms=5):
    n=len(G)
    if importance is None: importance=np.ones(n)
    importance=np.maximum(importance,1e-10)
    val,vec=np.linalg.eigh((G+G.T)/2)
    keep=val>max(val.max(),1)*1e-11
    F=vec[:,keep]*np.sqrt(np.maximum(val[keep],0))
    norms=np.sum(F*F,1)
    selected=[]; R=F.copy()
    for step in range(k):
        corr=np.maximum(R@F.T,0)
        scores=np.sum(importance[:,None]*corr*corr,axis=0)/np.maximum(norms,1e-12)
        scores[selected]=-np.inf
        selected.append(int(np.argmax(scores)))
        V=F[selected]
        reg=.002*np.maximum(norms[selected],1e-12)
        A=np.vstack([V.T,np.diag(np.sqrt(reg))])
        D=np.array([nnls(A,np.r_[f,np.zeros(len(selected))],maxiter=10*len(selected)+100)[0] for f in F])
        D[selected]=np.eye(len(selected))
        R=F-D@V
    V=F[selected]
    # Sparse positive reconstructions avoid cancellation between rectifier directions.
    for i in range(n):
        if i in selected: continue
        inds=np.argsort(D[i])[-max_terms:]
        A=np.vstack([V[inds].T,np.diag(np.sqrt(.002*np.maximum(norms[np.array(selected)[inds]],1e-12)))])
        dd=nnls(A,np.r_[F[i],np.zeros(len(inds))],maxiter=1000)[0]
        D[i]=0; D[i,inds]=dd
    D[selected]=np.eye(k)
    err=np.sum(importance[:,None]*(F-D@V)**2)/np.sum(importance[:,None]*F*F)
    return np.array(selected),D,float(err)

def renormalize(w,old_gram,Q,sigma,cap=2.5):
    G=kernel_gram(w,Q,sigma)
    scale=np.clip(np.sqrt(np.maximum(np.diag(old_gram),1e-12)/
                           np.maximum(np.diag(G),1e-12)),1/cap,cap)
    w=w*scale[:,None,None,None]
    G=G*scale[:,None]*scale[None,:]
    return w,G,scale

def pool_shift(w,Q,sigma):
    gx=kernel_gram(w,Q,sigma,diff=1)
    gy=kernel_gram(w,Q,sigma,diff=0)
    return (np.sqrt(np.maximum(np.diag(gx),0))+np.sqrt(np.maximum(np.diag(gy),0)))/np.sqrt(2*np.pi)
'''
open("/work/weight_design.py","w").write(code)
print("Saved coefficient-space utilities; no network evaluation routines are defined.")

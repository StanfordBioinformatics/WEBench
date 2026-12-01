# WHY: Define and inspect fixed analytical moment formulas for weight-only layer folding.
# No images, input examples, network forward calls, or behavior-based objectives are used.
import numpy as np
from scipy.special import ndtr
W = np.load("/work/source_weights.npz")

def rectifier_scales(mu, C):
    s = np.sqrt(np.maximum(np.diag(C), 1e-12))
    t = mu/s
    p = ndtr(t)
    ph = np.exp(-t*t/2)/np.sqrt(2*np.pi)
    m = s*ph + mu*p
    v = np.maximum((mu*mu+s*s)*p + mu*s*ph - m*m, 1e-12)
    D = p[:,None]*C*p[None,:]
    D += .5*(ph/s)[:,None]*(C*C)*(ph/s)[None,:]
    D += np.diag(np.maximum(v-np.diag(D),0))
    return m, D, p, s*ph

def conv_scales(K,b,m,C,rho,coords,stride=1,residual=False):
    K = K.reshape(K.shape[0],K.shape[1],-1)
    coords=np.array(coords)
    delta=coords[:,None,:]-coords[None,:,:]
    def cv(dy,dx):
        R = rho[0]**np.abs(delta[:,:,0]+dy)*rho[1]**np.abs(delta[:,:,1]+dx)
        return np.einsum('ois,ij,su,pju->op',K,C,R,K,optimize=True)
    mu=K.sum(2)@m+b
    V=cv(0,0)
    Cs=[cv(stride,0),cv(0,stride)]
    if residual:
        # K is the residual convolution, with the identity included explicitly.
        raise ValueError("Supply identity inside K instead.")
    return mu,V,Cs

def out_rho(mu,C,Cs):
    m,V,p,e=rectifier_scales(mu,C)
    s=np.sqrt(np.maximum(np.diag(C),1e-12))
    ph=np.exp(-.5*(mu/s)**2)/np.sqrt(2*np.pi)
    ans=[]
    for T in Cs:
        D=p[:,None]*T*p[None,:]+.5*(ph/s)[:,None]*T*T*(ph/s)[None,:]
        ans.append(float(np.clip(np.trace(D)/np.trace(V),.03,.98)))
    return m,V,p,e,ans

def full4():
    A=np.zeros((96,96,3,3))
    for g in range(4):
        A[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
    A[:,:,1,1]+=np.eye(96)
    return A

stats={}
m=np.zeros(3)
C=.75*np.ones((3,3))+.25*np.eye(3)
rho=[.88,.88]
for i in range(1,7):
    A=full4() if i==4 else W[f"conv{i}_w"]
    kh,kw=A.shape[-2:]
    dil=2 if i==3 else 1
    coords=[(dil*(y-kh//2),dil*(x-kw//2)) for y in range(kh) for x in range(kw)]
    step=2 if i<=2 else 1
    mu,V,Cs=conv_scales(A,W[f"conv{i}_b"],m,C,rho,coords,step)
    shift=np.zeros(len(mu))
    if i==3:
        r=float(np.clip((np.trace(Cs[0])+np.trace(Cs[1]))/(2*np.trace(V)),0,.98))
        shift=1.029375*np.sqrt(np.diag(V)*(1-r))
        scale=np.sqrt(r+(1-r)*.491715)
        mu=mu+shift
        V=V*scale**2
        Cs=[T*scale**2 for T in Cs]
    mout,Cout,p,e,rout=out_rho(mu,V,Cs)
    if i==3:
        rout=[r*r for r in rout]
    stats[f"m{i}"]=mout; stats[f"C{i}"]=Cout
    stats[f"mu{i}"]=mu; stats[f"V{i}"]=V
    stats[f"p{i}"]=p; stats[f"e{i}"]=e
    stats[f"rho{i}"]=np.array(rout); stats[f"poolshift{i}"]=shift
    print("layer",i,"affine scale mean/std range",
          np.round([mu.mean(),mu.min(),mu.max(),np.sqrt(np.diag(V)).mean()],3),
          "rectified scale",np.round([mout.mean(),np.sqrt(np.diag(Cout)).mean()],3),
          "slope",np.round([p.min(),p.mean(),p.max()],3),"spatial",np.round(rout,3))
    m,C,rho=mout,Cout,rout

# A pooling scale, used only as a fixed norm-based approximation.
factor=0.
for dy in range(8):
    for dx in range(8):
        for ey in range(8):
            for ex in range(8):
                factor += rho[0]**abs(dy-ey)*rho[1]**abs(dx-ex)/4096
gC=C*factor
gm=m
mu=W["fc1_w"]@gm+W["fc1_b"]
V=W["fc1_w"]@gC@W["fc1_w"].T
mh,Ch,p,e=rectifier_scales(mu,V)
stats.update(mg=gm,Cg=gC,mh=mh,Ch=Ch,muh=mu,Vh=V,ph=p,eh=e)
print("pool covariance factor",factor)
print("head slopes",np.round([p.min(),p.mean(),p.max()],3))
np.savez("/work/analytic_scales.npz",**stats)

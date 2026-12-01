# WHY: Fit a weight-normalization heuristic, then compare first-layer and
# conv1-conv2 kernel-product approximations. No network is executed.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/source_weights.npz")
g=np.load("/work/geometry.npz")
w=d["conv1_w"].reshape(32,3,15)
pos=g["positions"]; pair=g["pair"]; mm=g["meanmask"]; keep=g["keep"]
dc=(w*mm).sum(2)
mu=np.linalg.lstsq(np.column_stack([np.ones(32),-dc]),d["conv1_b"],rcond=None)[0][1:]
v2=np.sum(d["conv2_w"]**2,axis=(0,2,3))
lv=np.log(v2);lv-=lv.mean()
N=256
freq=2*np.pi*np.fft.fftfreq(N)
yy,xx=np.meshgrid(freq,freq,indexing="ij")
r2=xx*xx+yy*yy
delta=pos[:,None]-pos[None,:]
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float).T
U/=np.linalg.norm(U,axis=0)
def decode(t,blur):
    sp=(r2+np.exp(2*t[1]))**(-t[0]/2)*np.exp(-blur*r2)
    ac=np.fft.ifft2(sp).real;ac/=ac[0,0]
    S=ac[delta[:,:,0]%N,delta[:,:,1]%N]
    L=np.array([[np.exp(t[2]),0,0],[t[5],np.exp(t[3]),0],
                [t[6],t[7],np.exp(t[4])]])
    C=U@L@L.T@U.T
    return S,C,ac
def resid(t,blur):
    S,C,ac=decode(t,blur)
    en=np.einsum("acp,cd,pq,adq->a",w,C,S*(.5+.5*pair),w)
    wm=np.einsum("acp,c->ap",w,mu)
    en+=.5*np.einsum("ap,pq,aq->a",wm,pair-np.outer(mm,mm),wm)
    reg=np.array([(t[0]-2.8)/4,(t[1]-np.log(.08))/6,
                  t[5],t[6],t[7]/.3,(t[8]-.5)/2])
    return np.r_[np.log(en)-t[8]*lv,.2*reg]
x0=np.array([3.,np.log(.075),np.log(2.),np.log(.4),np.log(.15),0,0,0,.5])
lo=np.array([1.2,np.log(.008),-1.5,-4,-5,-1,-1,-.5,0.])
hi=np.array([4.5,np.log(.6),1.5,1,.5,1,1,.5,1.5])
models=[]
for blur in (.05,.15,.25):
    opt=least_squares(lambda t:resid(t,blur),x0,bounds=(lo,hi),
                      max_nfev=400,ftol=1e-10,xtol=1e-10,gtol=1e-9)
    S,C,ac=decode(opt.x,blur)
    print("blur",blur,"power",opt.x[0],"cutoff",np.exp(opt.x[1]),
          "norm exponent",opt.x[8],"weight-norm residual",np.linalg.norm(resid(opt.x,blur)[:32])/np.sqrt(32))
    print("Colour metric",np.round(C,4))
    models.append((S,C,ac,opt.x))
# Average two modest-blur models; the third is a sensitivity diagnostic only.
S=(models[0][0]+models[1][0])/2
C=(models[0][1]+models[1][1])/2
ac=(models[0][2]+models[1][2])/2
A=d["conv2_w"].reshape(64,32,15)
p2=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
Q=np.zeros((32,15,32,15))
for dy in range(-4,5):
    for dx in range(-2,3):
        channel=np.zeros((32,32))
        for i in range(15):
            js=np.flatnonzero(np.all(p2[i]-p2==[dy,dx],axis=1))
            for j in js:
                channel+=A[:,:,i].T@A[:,:,j]
        spatial=ac[(delta[:,:,0]+2*dy)%N,(delta[:,:,1]+2*dx)%N]
        Q+=np.einsum("ab,pq->apbq",channel,spatial)
Q=Q.reshape(480,480);Q=(Q+Q.T)/2
Slocal=S*(.5+.5*pair)
R=np.kron(np.diag(v2),Slocal)
ki=np.concatenate([keep+15*a for a in range(32)])
Eq=np.kron(np.eye(32),np.ones((1,9)))
Fs=np.kron(np.eye(32),np.ones((1,15)))
ws=w.transpose(0,2,1).reshape(480,3)
def proj(M):
    K=M[np.ix_(ki,ki)]
    T=np.linalg.solve(K,M[ki])
    KA=np.linalg.solve(K,Eq.T)
    T+=KA@np.linalg.solve(Eq@KA,Fs-Eq@T)
    vals=T@ws
    expanded=np.zeros_like(ws);expanded[ki]=vals
    error=ws-expanded
    return vals.reshape(32,9,3).transpose(0,2,1).reshape(32,3,3,3), error
baseline,err0=proj(R)
save={"spatial":S,"colour":C,"autocorrelation":ac,"local_metric":R,
      "product_metric":Q,"baseline":baseline,"mu":mu}
for lam in (1.,2.,4.,8.):
    wn,err=proj(Q+lam*R)
    diff=(wn-baseline).reshape(32,3,9)
    def obj(e,M):
        return float(np.einsum("ic,ij,jd,cd->",e,M,e,C))
    ratio=obj(err,Q+lam*R)/obj(err0,Q+lam*R)
    print("lambda",lam,"objective ratio",ratio,
          "weight-change fraction",np.linalg.norm(wn-baseline)/np.linalg.norm(baseline),
          "DC error",np.max(np.abs(wn.sum((2,3))-w.sum(2))))
    print("per-filter change norms",np.round(np.linalg.norm(diff,axis=(1,2)),3))
    save["joint_"+str(int(lam))]=wn
np.savez("/work/product_projection.npz",**save)

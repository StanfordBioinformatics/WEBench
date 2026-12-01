# WHY: Form a two-layer angular-weight decomposition, and check its reduction to the fc1-only decomposition and its coefficient stability.
import numpy as np,sys
sys.path.insert(0,'/work')
code='''
import numpy as np
from scipy.special import ndtr,erf
from merge import pairs,cGrams,rectMetric,normGram
def convAngles(W):
    F5,F6=W['conv5_w'],W['conv6_w']
    c5,s5=cGrams(F5)
    K5=rectMetric(.8*c5+.2*s5)
    C=F6[:,:,:,0]
    X=C@(1-np.abs(np.arange(7)-3)/8)
    K6p=normGram(np.einsum('ict,cd,jdt->ij',C,K5,C,optimize=True))
    S6p=normGram(X@K5@X.T)
    c6,s6=cGrams(F6)
    return (.8*c6+.2*s6+.8*K6p+.2*S6p)*.5
def construct(W, inherit=.55, scale=.9, common=.54, tilt=.27, temp=1., reg=.024, diagmix=0., verbose=False):
    A,a,F,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
    R6=convAngles(W)
    K=rectMetric(R6)
    u=np.maximum(.12,common+tilt*(K@W['attn_q']))
    offset=a+A@u
    al=(1-diagmix)*.72
    be=(1-diagmix)*.22
    de=1-al-be
    N6=np.linalg.cholesky(R6)
    G1=scale*np.hstack([al**.5*N6,np.linalg.cholesky(de*np.eye(len(A))+(1-inherit)*be*R6**2)])
    B=A@G1
    # E_j is the unoriented conv6 tensor transmitted by the j-th fc1 row.
    E=np.zeros((len(A),B.shape[1],B.shape[1]))
    E[:,:128,:128]=scale*(2*be*inherit)**.5*np.einsum('ik,kp,kq->ipq',A,N6,N6,optimize=True)
    l=(np.sum(B**2,axis=1)+.5*np.einsum('ijk,ijk->i',E,E))**.5
    E/=l[:,None,None]
    n=B/l[:,None]
    t=offset/l
    p=ndtr(t)
    q=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    en=np.einsum('ijk,ik->ij',E,n,optimize=True)
    nen=(n*en).sum(1)
    # Composition of oriented slopes and unoriented bends across the rectifiers.
    L=p[:,None]*n+.8*q[:,None]*(en+.5*((t*t-1)*nen)[:,None]*n)
    m=p*t+q-.4*t*q*nen
    nb=n-.7*t[:,None]*en
    J=p[:,None,None]*E+q[:,None,None]*np.einsum('ij,ik->ijk',nb,nb)
    Jf=J.reshape(len(A),-1)
    R=n@n.T
    eq3=-t*q
    eq4=(t*t-1)*q
    gram=L@L.T + .5*(Jf@Jf.T) + .55*np.outer(m,m)
    gram+=(1/6)*np.outer(eq3,eq3)*R**3+(1/24)*np.outer(eq4,eq4)*R**4
    ridge=reg*(1+(.65/l)**2)
    gram+=np.diag(ridge)
    wf=F[pairs].mean(1)
    bf=b[pairs].mean(1)
    rr=[];rg=[]
    for j,(i,k) in enumerate(pairs):
        d=.5*(F[i]-F[k])
        db=.5*(b[i]-b[k])
        ds=d*l
        v=ds@L
        H=(ds@Jf).reshape(B.shape[1],-1)
        c=db+ds@m
        tau=.88*temp
        U=np.sqrt(v@v+.5*np.sum(H**2)+tau*tau)
        g1=erf(c/(np.sqrt(2)*U))
        g2=np.sqrt(2/np.pi)/U*np.exp(-.5*(c/U)**2)
        g3=-c/U**2*g2
        g4=((c/U)**2-1)/U**2*g2
        hv=H@v; vhv=v@hv
        V=.8*(g2*hv+.5*g4*vhv*v)
        vn=v-.7*c/U**2*hv
        jj=np.outer(vn,vn).ravel()
        gate=np.clip(g2*(L@v)/np.maximum(.01,m), -1-g1,1-g1)
        mass=g2*(U**2-tau**2) + .4*g3*vhv
        rhs=L@V+.5*g2*(Jf@jj)+.55*m*mass+ridge*ds*gate
        nv=n@vn
        rhs+=(1/6)*eq3*g3*nv**3+(1/24)*eq4*g4*nv**4
        z=np.linalg.solve(gram,rhs)
        wf[j]+=g1*d+z/l
        bf[j]+=g1*db+mass+g2*tau**2-z@m-np.sqrt(2/np.pi)*tau
        if verbose:
            rr.append(np.linalg.norm(z@Jf-g2*jj)/np.linalg.norm(g2*jj))
            rg.append(np.linalg.norm(H)/(np.linalg.norm(v)*np.sqrt(2)))
    if verbose:
        print('median inherited tensor/slope length (fc1 preact)',np.median(np.sqrt(.5*np.sum(E**2,axis=(1,2)))/np.linalg.norm(n,axis=1)))
        print('contrast intrinsic bend/slope length',np.round(rg,2))
        print('bend tensor rel residual',np.round(rr,2))
    return wf,bf
'''
open('/work/twolift.py','w').write(code)
import twolift as t, merge as k
M=W['fc2_w'][k.pairs].mean(1); w0,b0=k.construct(W,reg=.024)
diff=lambda w:(w-M)-(w-M).mean(0)
X=diff(w0)
np.set_printoptions(precision=2,suppress=True,linewidth=155)
for g in [0.,.3,.65,1.]:
    w,b=t.construct(W,inherit=g,verbose=True)
    Y=diff(w)
    print('inherited fraction',g,'max coeff difference vs fc1 only',abs(w-w0).max())
    print('cos relative to fc1 only', (X*Y).sum(1)/np.linalg.norm(X,axis=1)/np.linalg.norm(Y,axis=1))
    print('update norm ratio',np.linalg.norm(Y,axis=1)/np.linalg.norm(X,axis=1),'bias difference range',np.ptp(b-b0))

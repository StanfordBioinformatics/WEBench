# WHY: Construct and compare weight-tensor lifts with ordinary and contrast-emphasized normal geometry.
import sys, numpy as np
sys.path.insert(0,'/work')
import construct as h
text=open('/work/construct.py').read()
start=text.index('def construct(')
prefix=text[:start]
code='''
def construct(W, scale=.9, common=.54, tilt=.27, temp=1., reg=.022, bend=1.,
              focus=0., shape=1., diagmix=0., base_metric=None, verbose=False):
    A,a,F,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
    K=fcMetric(W) if base_metric is None else base_metric
    u=np.maximum(.12,common+tilt*(K@W['attn_q']))
    K=(1-diagmix)*K + diagmix*np.eye(len(K))
    B=scale*(A@np.linalg.cholesky(K))
    offset=a+A@u
    p0=ndtr(offset/np.linalg.norm(B,axis=1))
    newF=F[pairs].mean(1)
    newb=b[pairs].mean(1)
    for j,(i,k) in enumerate(pairs):
        d=.5*(F[i]-F[k])
        db=.5*(b[i]-b[k])
        # Rank-one change to incoming-normal metric, along the within-pair contrast.
        vhat=(p0*d)@B
        vhat/=max(1e-9,np.linalg.norm(vhat))
        BB=B+(np.sqrt(1+focus)-1)*np.outer(B@vhat,vhat)
        l=np.linalg.norm(BB,axis=1)
        n=BB/l[:,None]
        R=n@n.T
        t=offset/l
        p=ndtr(t)
        q=np.exp(-.5*t**2)/np.sqrt(2*np.pi)
        m=q+t*p
        eq3=-t*q
        eq4=(t*t-1)*q
        gram=np.outer(p,p)*R+.5*np.outer(q,q)*R**2+.55*np.outer(m,m)
        gram+=shape*((1/6)*np.outer(eq3,eq3)*R**3+(1/24)*np.outer(eq4,eq4)*R**4)
        ridge=reg*(1+(.65/l)**2)
        gram+=np.diag(ridge)
        v=(d*l*p)@n
        H=n.T@((d*l*q)[:,None]*n)
        c=db+(d*l)@m
        r=np.linalg.norm(v)
        er2=.5*np.sum(H**2)
        tau=.88*temp
        U=(r*r+er2+tau*tau)**.5
        g1=erf(c/(np.sqrt(2)*U))
        g2=np.sqrt(2/np.pi)/U*np.exp(-.5*(c/U)**2)
        g3=-c/U**2*g2
        g4=((c/U)**2-1)/U**2*g2
        hv=H@v
        vhv=v@hv
        V=.8*(g2*hv+.5*g4*vhv*v)
        vn=v-.7*(c/U**2)*hv
        gate=np.clip(g2*(n@v)*p/np.maximum(.01,m), -1-g1,1-g1)
        prior=l*d*gate
        mass=g2*(U**2-tau**2) + .4*g3*vhv
        rhs=p*(n@V)+.5*q*g2*(n@vn)**2+.55*m*mass+ridge*prior
        nv=n@vn
        rhs+=shape*((1/6)*eq3*g3*nv**3+(1/24)*eq4*g4*nv**4)
        z=np.linalg.solve(gram,rhs)
        dw=z/l
        cb=mass+g2*tau**2-z@m-np.sqrt(2/np.pi)*tau
        newF[j]+=bend*(g1*d+dw)
        newb[j]+=bend*(g1*db+cb)
    return newF,newb
'''
open('/work/bend.py','w').write(prefix+code)
import bend as k
np.set_printoptions(precision=3,suppress=True,linewidth=150)
M=W['fc2_w'][h.pairs].mean(1)
base,b0=h.construct(W)
delta=lambda w:(w-M)-(w-M).mean(0)
X=delta(base)
for name,kw in [('check algebra',dict(shape=0)),('higher terms',dict()),('focus 0.75',dict(focus=.75)),('focus 2',dict(focus=2)),('isotropic blend + focus',dict(diagmix=.3,focus=.75))]:
    w,b=k.construct(W,**kw);Y=delta(w)
    print(name,'\nrow correction norm ratio',np.linalg.norm(Y,axis=1)/np.linalg.norm(X,axis=1))
    print('cos relative to first design', (X*Y).sum(1)/np.linalg.norm(X,axis=1)/np.linalg.norm(Y,axis=1))
    print('bias differences relative to first design',b-b0)

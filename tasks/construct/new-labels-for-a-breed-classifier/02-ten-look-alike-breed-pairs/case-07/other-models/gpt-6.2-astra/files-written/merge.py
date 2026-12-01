
import numpy as np
from scipy.special import ndtr, erf
pairs=np.array([[0,3],[6,8],[2,5],[11,17],[13,16],[15,19],[12,14],[7,18],[9,10],[1,4]])
def normGram(M):
    r=np.sqrt(np.maximum(1e-12,np.diag(M)))
    return M/r[:,None]/r
def cGrams(F):
    n=len(F)
    C=F.reshape(n,-1)
    S=F.sum((2,3))
    return normGram(C@C.T),normGram(S@S.T)
def rectMetric(R):
    return .72*R+.22*R**2+.06*np.eye(len(R))
def fcMetric(W):
    F5,F6=W['conv5_w'],W['conv6_w']
    c5,s5=cGrams(F5)
    K5=rectMetric(.8*c5+.2*s5)
    C=F6[:,:,:,0]
    X=C@(1-np.abs(np.arange(7)-3)/8)
    K6p=normGram(np.einsum('ict,cd,jdt->ij',C,K5,C,optimize=True))
    S6p=normGram(X@K5@X.T)
    c6,s6=cGrams(F6)
    return rectMetric((.8*c6+.2*s6+.8*K6p+.2*S6p)/2)


def construct(W, scale=.9, common=.54, tilt=.27, temp=1., reg=.022, bend=1.,
              focus=0., shape=1., diagmix=0., base_metric=None, local=0., localspread=0., verbose=False):
    A,a,F,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
    K=fcMetric(W) if base_metric is None else base_metric
    u=np.maximum(.12,common+tilt*(K@W['attn_q']))
    K=(1-diagmix)*K + diagmix*np.eye(len(K))
    B=scale*(A@np.linalg.cholesky(K))
    offset0=a+A@u
    p0=ndtr(offset0/np.linalg.norm(B,axis=1))
    newF=F[pairs].mean(1)
    newb=b[pairs].mean(1)
    for j,(i,k) in enumerate(pairs):
        d=.5*(F[i]-F[k])
        db=.5*(b[i]-b[k])
        # Rank-one change to incoming-normal metric, along the within-pair contrast.
        vhat=(p0*d)@B
        vhat/=max(1e-9,np.linalg.norm(vhat))
        normals=((F[[i,k]]-F.mean(0))*p0)@B
        normals/=np.linalg.norm(normals,axis=1,keepdims=True)
        mid=normals.mean(0)
        sep=(normals[0]-normals[1])*.5
        # Add affine offsets in proportion to each incoming normal's
        # alignment with the equal-member bisector. The equal-member
        # separation gives a second rank-one orientation emphasis.
        offset=offset0+local*(B@mid)
        BB=B+(np.sqrt(1+focus)-1)*np.outer(B@vhat,vhat)
        es=np.linalg.norm(sep)
        BB=BB+(np.sqrt(1+localspread**2*es**2)-1)*np.outer(BB@sep,sep)/max(1e-10,es**2)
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

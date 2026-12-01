# WHY: Implement a weight-only rectifier-normal lift for the breed-pair contrast, and inspect its geometry and scales.
import numpy as np
code = '''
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

def construct(W, scale=.9, common=.54, tilt=.27, temp=1., reg=.022, bend=1., verbose=False):
    A,a,F,b=[W[k] for k in ['fc1_w','fc1_b','fc2_w','fc2_b']]
    # Center affine coordinates and choose the fc1 incoming-normal metric.
    # The common-channel component reflects folded BN + positive part,
    # and the tilt is along the attention-query weight in the same metric.
    K=fcMetric(W)
    u=np.maximum(.12, common + tilt*(K@W['attn_q']))
    B=scale*(A@np.linalg.cholesky(K))
    l=np.linalg.norm(B,axis=1)
    n=B/l[:,None]
    R=n@n.T
    t=(a+A@u)/l
    # Smooth positive-part normal signatures: mass m, signed slope p*n,
    # unoriented bend q*n*n^T, all for unit length normals.
    p=ndtr(t)
    q=np.exp(-.5*t**2)/np.sqrt(2*np.pi)
    m=q+t*p
    gram=np.outer(p,p)*R+.5*np.outer(q,q)*R**2+.55*np.outer(m,m)
    # Keep coefficients stable in unsupported normal directions.
    ridge=reg*(1+(.65/l)**2)
    gram+=np.diag(ridge)
    newF=F[pairs].mean(1)
    newb=b[pairs].mean(1)
    stats=[]
    for j,(i,k) in enumerate(pairs):
        d=(F[i]-F[k])/2
        db=(b[i]-b[k])/2
        v=(d*l*p)@n
        H=n.T@((d*l*q)[:,None]*n)
        c=db+(d*l)@m
        r=np.linalg.norm(v)
        er2=.5*np.sum(H**2)
        # Signed slope and bend strength of a soft absolute contrast.
        # tau is the extra angular smoothing at a near-tie between breeds.
        tau=.88*temp
        U=(r*r+er2+tau*tau)**.5
        g1=erf(c/(np.sqrt(2)*U))
        g2=np.sqrt(2/np.pi)/U*np.exp(-.5*(c/U)**2)
        hv=H@v
        vhv=v@hv
        # Cross orientation from the part of the contrast that is itself bent.
        V=.8*g2*(hv+.5*((c/U)**2-1)*vhv*v/U**2)
        vn=v-.7*(c/U**2)*hv
        Q=g2*np.outer(vn,vn)
        # Orientation-gated part of each breed-weight difference as a mild prior.
        gate=np.clip(g2*(n@v)*p/np.maximum(.01,m), -1-g1,1-g1)
        prior=l*d*gate
        mass=g2*(U**2-tau**2) - .4*g2*(c/U**2)*vhv
        rhs=p*(n@V)+.5*q*g2*(n@vn)**2+.55*m*mass+ridge*prior
        z=np.linalg.solve(gram,rhs)
        dw=z/l
        cb=mass+g2*tau**2-z@m
        # A common additive constant from smoothing is immaterial.
        cb-=np.sqrt(2/np.pi)*tau
        newF[j]+=bend*(g1*d+dw)
        newb[j]+=bend*(g1*db+cb)
        if verbose:
            L=(p*z)@n
            J=n.T@((z*q)[:,None]*n)
            stats.append([r,np.sqrt(er2),c,g1,np.linalg.norm(d),np.linalg.norm(dw),np.linalg.norm(g1*d+dw),
                          np.linalg.norm(V),np.linalg.norm(V-L),np.linalg.norm(J-Q)/max(.0001,np.linalg.norm(Q)),
                          mass,z@m,cb])
    if verbose:
        print('scale, common, tilt, temp, reg, bend',scale,common,tilt,temp,reg,bend)
        print('normal offset quantiles',np.quantile(t,[0,.1,.5,.9,1]))
        print('r, bend scale, affine c, sign, |d|, |lift|, |correction|, |slope|, slope resid, tensor rel resid, dynamic mass, restored mass, lift bias')
        print(np.array(stats))
        print('final centered row norms',np.linalg.norm(newF-newF.mean(0),axis=1))
        print('bias',newb)
    return newF,newb
'''
open('/work/construct.py','w').write(code)
exec(code)
np.set_printoptions(precision=2, suppress=True,linewidth=155)
wf,bf=construct(W,verbose=True)

# WHY: Contract weights with analytic Gaussian-field covariance models and unchanged BN-folded biases; no specific input or hidden activation is evaluated.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import lsq_linear
from numpy.polynomial.legendre import leggauss
w=np.load('/work/weights.npz')
A=w['conv2_w'].reshape(64,-1)
M3=w['conv3_w'].sum((2,3))
# Original channel-mean proxies from the unchanged successor's folded bias.
orig=[]
for beta in [-.15,0,.15]:
    for ridge in [.03,.3,3]:
        fit=lsq_linear(np.vstack([M3,np.sqrt(ridge)*np.eye(64)]),
                       np.r_[-w['conv3_b']+beta,np.full(64,np.sqrt(ridge)*.30)],
                       bounds=(.015,1.5),tol=1e-10)
        orig.append(fit.x)
orig=np.array(orig)
print('Original mean proxies: median range',np.round([orig.mean(),orig.min(),orig.max()],4),
      'residual std',np.std(M3@orig.mean(0)+w['conv3_b']))
# Linear filter dictionary at all 15 conv2 patch positions.
B=np.zeros((64//2*15,3*11*9))
for c in range(32):
    for a in range(5):
        for b in range(3):
            row=(c*5+a)*3+b
            for rgb in range(3):
                for u in range(3):
                    for v in range(5):
                        B[row,(rgb*11+(2*a+u))*9+2*b+v]=w['conv1_w'][c,rgb,u,v]
gy,gx=np.mgrid[:11,:9]
coords=np.c_[gy.ravel(),gx.ravel()]
distance=((coords[:,None]-coords[None,:])**2).sum(2)
Ccolor=.85*np.ones((3,3))+.15*np.eye(3)
mu=np.repeat(w['conv1_b'],15)
phi=lambda x: np.exp(-x*x/2)/np.sqrt(2*np.pi)
D=np.load('/work/pathstats.npz')['signed']
D/=np.linalg.norm(D,axis=1,keepdims=True)
Dp=np.load('/work/class_weight_directions_conv2.npy').mean((2,3))
Dp/=Dp.sum(1,keepdims=True)
nodes,ww=leggauss(24); nodes=(nodes+1)/2;ww=ww/2
records=[]
for length in [.65,1.2,2.2,4.,8.]:
    spatial=.95*np.exp(-distance/(2*length**2))+.05*np.eye(99)
    C=np.kron(Ccolor,spatial)
    for amp in [.6,1.0,1.4]:
        K=(B@C@B.T)*amp**2
        sd=np.sqrt(np.diag(K))
        rho=np.clip(K/np.outer(sd,sd),-.999999,.999999)
        alpha=mu/sd; aa=alpha[:,None];bb=alpha[None,:]
        P=ndtr(aa)*ndtr(bb)
        for node,weight in zip(nodes,ww):
            t=rho*node; den=1-t*t
            P+=weight*rho*np.exp(-(aa*aa+bb*bb-2*t*aa*bb)/(2*den))/(2*np.pi*np.sqrt(den))
        root=np.sqrt(1-rho*rho)
        E=(mu[:,None]*mu[None,:]+K)*P
        E+=mu[:,None]*sd[None,:]*phi(bb)*ndtr((aa-rho*bb)/root)
        E+=mu[None,:]*sd[:,None]*phi(aa)*ndtr((bb-rho*aa)/root)
        E+=np.outer(sd,sd)*root/(2*np.pi)*np.exp(-(aa*aa+bb*bb-2*rho*aa*bb)/(2*(1-rho*rho)))
        m=sd*phi(alpha)+mu*ndtr(alpha)
        C1=E-np.outer(m,m)
        second=(sd*sd+mu*mu)*ndtr(alpha)+mu*sd*phi(alpha)
        np.fill_diagonal(C1,second-m*m)
        m2pre=A@m+w['conv2_b']
        s2=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',A,C1,A,optimize=True),1e-8))
        a2=m2pre/s2
        m2=s2*phi(a2)+m2pre*ndtr(a2)
        delta=m2[None,:]-orig
        score=(delta@D.T).mean(0)
        relevance=(delta@Dp.T).mean(0)
        records.append((length,amp,*score,*relevance))
        print('length/amp',length,amp,'conv1/conv2 means',round(m.mean(),3),round(m2.mean(),3),
              'signed lowest',np.argsort(score)[:6].tolist(),
              'positive lowest',np.argsort(relevance)[:6].tolist())
records=np.array(records)
np.savez('/work/moment_diagnostics.npz',records=records,original_mean_proxies=orig)
for mode,sc in [('signed',records[:,2:18]),('positive',records[:,18:34])]:
    sc=(sc-sc.mean(1,keepdims=True))/(sc.std(1,keepdims=True)+1e-9)
    print(mode,'mean standardized score:',np.round(sc.mean(0),3))

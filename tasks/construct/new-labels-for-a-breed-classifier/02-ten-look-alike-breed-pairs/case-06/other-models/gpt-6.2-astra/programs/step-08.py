# WHY: Build a filter-direction metric and measure the lengths and tilts that would govern a contrast cue.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=2,suppress=True,linewidth=160)
src="""import numpy as np
from scipy.special import ndtr
p=np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
M=W['fc1_w']; A=W['fc2_w']; b=W['fc2_b']; bias=W['fc1_b']
C=A[p].mean(1); c=b[p].mean(1); D=(A[p[:,0]]-A[p[:,1]])/2
db=(b[p[:,0]]-b[p[:,1]])/2
def corr(G):
    s=np.sqrt(G.diagonal().clip(1e-12))
    return (G/s[:,None]/s).clip(-1,1)
def rect(R):
    return (np.sqrt((1-R**2).clip(0))+(np.pi-np.arccos(R))*R-1)/(np.pi-1)
def kc(v,R):
    v=v.reshape(*v.shape[:2],-1)
    G=np.einsum("ois,ij,pjs->op",v,R,v,optimize=True)
    H=v.sum(2)@R@v.sum(2).T
    return 0.65*corr(G)+0.35*corr(H)
def metric():
    g5=rect(kc(W['conv5_w'],np.eye(96)))
    g6=rect(kc(W['conv6_w'],0.5*np.eye(128)+0.5*g5))
    return 0.2*np.eye(128)+0.8*g6
R=metric()
phi=lambda x: np.exp(-x**2/2)/np.sqrt(2*np.pi)
"""
open('/work/geom.py','w').write(src)
exec(src)
for scale,offset in [(1.,.0),(.8,.8),(.6,.8)]:
    U=scale*M@np.linalg.cholesky(R)
    s=np.linalg.norm(U,axis=1); v=U/s[:,None]
    m=offset*M.sum(1)+bias
    t=m/s; P=ndtr(t);F=phi(t)
    size=s*F+m*P; signed=P[:,None]*U; hess_s=s*F
    a=D@signed
    d0=D@size+db; l=np.linalg.norm(a,axis=1)
    normq=np.sqrt(np.diag((D*hess_s)@((v@v.T)**2)@(D*hess_s).T))
    print('metric scale/row sum coef',scale,offset)
    print('p quantiles',np.percentile(P,np.arange(11)*10))
    print('pair contrast length',l,'contrast tilt',d0/l)
    print('ratio 2nd order norm relative to signed normal',normq/l)

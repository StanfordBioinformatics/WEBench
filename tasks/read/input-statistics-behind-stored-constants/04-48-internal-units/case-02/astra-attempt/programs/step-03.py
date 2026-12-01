# WHY: Build analytic population-variance equations and their Jacobian, using weights only.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

W = dict(np.load("/work/weights.npz"))
L = np.load("/work/linear.npz")
A, V = W["W1"], W["W2"]
n = A.shape[1]
pairs = [(i,j) for i in range(n) for j in range(i,n)]
S0 = np.zeros((n,n))
for k,(i,j) in enumerate(pairs):
    S0[i,j] = S0[j,i] = L["particular"][k]

# Components of the graph of coordinates co-occurring in a first-layer row.
adj = (np.abs(A)>1e-14).T.astype(int) @ (np.abs(A)>1e-14).astype(int)
groups = []
remaining = set(range(n))
while remaining:
    comp = {min(remaining)}
    while True:
        grown = comp | {j for i in comp for j in remaining if adj[i,j]}
        if grown == comp:
            break
        comp = grown
    groups.append(sorted(comp))
    remaining -= comp
gid = np.empty(n,dtype=int)
B = np.zeros((n,n))
for k,inds in enumerate(groups):
    gid[inds] = k
    ev,Q = np.linalg.eigh(S0[np.ix_(inds,inds)])
    B[np.ix_(inds,inds)] = (Q*np.sqrt(ev))@Q.T
S0 = B@B.T
unknown = [(i,j) for i in range(n) for j in range(i+1,n) if gid[i]!=gid[j]]
U = (A@B)/np.sqrt(W["v1"])[:,None]
ii,jj = np.triu_indices(A.shape[0],1)
R0 = (U@U.T)[ii,jj]
Rmap = np.array([U[ii,i]*U[jj,j]+U[ii,j]*U[jj,i] for i,j in unknown]).T
active = np.linalg.norm(Rmap,axis=1)>1e-12
g = np.abs(W["g1"])
t = W["be1"]/g
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
e = phi+t*ndtr(t)
vh = g*g*((1+t*t)*ndtr(t)+t*phi-e*e)
coef = 2*V[:,ii]*V[:,jj]*(g[ii]*g[jj])[None,:]
a,b = t[ii], t[jj]
ea,eb = e[ii],e[jj]

def pair_moments(r, aa, bb, order=64):
    # Cov[(N1+aa)+,(N2+bb)+], and its derivative w.r.t. correlation.
    r=np.asarray(r)
    aa,bb=np.broadcast_arrays(aa,bb)
    pa=np.exp(-aa*aa/2)/np.sqrt(2*np.pi)
    pb=np.exp(-bb*bb/2)/np.sqrt(2*np.pi)
    eprod=(pa+aa*ndtr(aa))*(pb+bb*ndtr(bb))
    cov=np.empty_like(r)
    prob=np.empty_like(r)
    pos=r>=1-2e-14
    neg=r<=-1+2e-14
    mid=~(pos|neg)
    if np.any(pos):
        lo=np.minimum(aa[pos],bb[pos])
        hi=np.maximum(aa[pos],bb[pos])
        prob[pos]=ndtr(lo)
        cov[pos]=(1+aa[pos]*bb[pos])*prob[pos]+hi*np.exp(-lo*lo/2)/np.sqrt(2*np.pi)-eprod[pos]
        cov[pos]+=(r[pos]-1)*prob[pos]
    if np.any(neg):
        valid=(aa[neg]+bb[neg])>0
        prob[neg]=np.maximum(ndtr(aa[neg])+ndtr(bb[neg])-1,0)
        joint=(aa[neg]*bb[neg]-1)*prob[neg]+(bb[neg]*pa[neg]+aa[neg]*pb[neg])*valid
        cov[neg]=joint-eprod[neg]+(r[neg]+1)*prob[neg]
    if np.any(mid):
        rr=r[mid]
        x,y=aa[mid],bb[mid]
        nodes,weights=leggauss(order)
        theta=np.arcsin(rr)
        ang=theta[:,None]*(nodes[None,:]+1)/2
        sn=np.sin(ang)
        cs2=np.cos(ang)**2
        # Nonnegative form of the Gaussian exponent, avoiding cancellation.
        exponent=-((x[:,None]-sn*y[:,None])**2/cs2+y[:,None]**2)/2
        integral=theta*np.sum(np.exp(exponent)*weights[None,:],axis=1)/(4*np.pi)
        p=ndtr(x)*ndtr(y)+integral
        p=np.clip(p,np.maximum(ndtr(x)+ndtr(y)-1,0),np.minimum(ndtr(x),ndtr(y)))
        s=np.sqrt(1-rr*rr)
        density=np.exp(-((x-rr*y)**2/(s*s)+y*y)/2)/(2*np.pi*s)
        joint=(rr+x*y)*p+x*pb[mid]*ndtr((x-rr*y)/s)+y*pa[mid]*ndtr((y-rr*x)/s)+(s*s)*density
        cov[mid]=joint-eprod[mid]
        prob[mid]=p
    return cov,prob

fixed_cov,_=pair_moments(R0[~active],a[~active],b[~active],order=256)
base=(V*V)@vh+coef[:,~active]@fixed_cov
coef_active=coef[:,active]
R=Rmap[active]
rbase=R0[active]
aa,bb=a[active],b[active]
scale=np.maximum(W["v2"],0.05)

class Model:
    def __init__(self,order=64):
        self.order=order
        self.last=None
    def calc(self,q):
        if self.last is None or not np.array_equal(q,self.last):
            corr=rbase+R@q
            cov,der=pair_moments(corr,aa,bb,self.order)
            self.val=(base+coef_active@cov-W["v2"])/scale
            self.jacval=(coef_active@(der[:,None]*R))/scale[:,None]
            self.last=q.copy()
        return self.val,self.jacval
    def fun(self,q):
        return self.calc(q)[0]
    def jac(self,q):
        return self.calc(q)[1]

def sigma(q):
    T=np.eye(n)
    for k,(i,j) in enumerate(unknown):
        T[i,j]=T[j,i]=q[k]
    return B@T@B.T

def whitened(q):
    T=np.eye(n)
    for k,(i,j) in enumerate(unknown):
        T[i,j]=T[j,i]=q[k]
    return T
'''
Path("/work/moments.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import moments as M
model=M.Model()
q=np.zeros(len(M.unknown))
res,J=model.calc(q)
direction=np.cos(np.arange(len(q)))
direction/=np.linalg.norm(direction)
eps=1e-5
fd=(model.fun(q+eps*direction)-model.fun(q-eps*direction))/(2*eps)
print("groups",M.groups)
print("unknowns",len(q),"variable hidden-pair moments",M.active.sum())
print("initial relative variance residual norm/max",np.linalg.norm(res),np.max(np.abs(res)))
print("Jacobian singular values",np.linalg.svd(J,compute_uv=False))
print("Jacobian directional finite-difference error",np.max(np.abs(fd-J@direction)))
print("covariance linear-constraint error",np.max(np.abs(np.einsum("ik,kl,il->i",W["W1"],M.S0,W["W1"])-W["v1"])))

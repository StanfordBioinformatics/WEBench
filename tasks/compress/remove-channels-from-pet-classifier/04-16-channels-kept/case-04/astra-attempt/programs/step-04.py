# WHY: Define and verify a compression objective made solely from algebraic weight tensors.
import numpy as np, scipy.linalg as la
from scipy.special import ndtr, eval_hermitenorm, factorial
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize, brentq
z=np.load("/work/folded.npz")
A,b,B,c,F,gamma,beta=[z[n] for n in ["A","b","B","c","C","gamma","beta"]]
k=16
degree=6
ridge=1e-5
An=A/np.linalg.norm(A,axis=1)[:,None]
R=An@An.T
ev,Q=np.linalg.eigh(R)
U=Q*np.sqrt(np.maximum(ev,1e-12))[None,:]
Uinv=(Q/np.sqrt(np.maximum(ev,1e-12))[None,:]).T
H=0.5*np.eye(128)+0.5*(F.T@F)/(np.linalg.norm(F)**2/128)
def coeff(t):
    phi=np.exp(-0.5*t*t)/np.sqrt(2*np.pi)
    cs=[ndtr(t)]
    ds=[phi]
    for n in range(2,degree+1):
        v=(-1.)**(n-2)*phi/np.sqrt(factorial(n))
        cs.append(v*eval_hermitenorm(n-2,t))
        ds.append(-v*eval_hermitenorm(n-1,t))
    return np.array(cs),np.array(ds)
source_coeff=coeff(beta/gamma)[0]*gamma[None,:]
BH=B.T@H
BB=BH@B
const=sum(np.sum(BB*(source_coeff[n][:,None]*source_coeff[n][None,:])*(R**(n+1)))
          for n in range(degree))
first=(B*source_coeff[0][None,:])@U
_,ss,vt=np.linalg.svd(first,full_matrices=False)
source_mean=gamma*np.exp(-0.5*(beta/gamma)**2)/np.sqrt(2*np.pi)+beta*ndtr(beta/gamma)
def evaluate(x, details=False):
    Z=x[:k*128].reshape(k,128)
    norms=np.linalg.norm(Z,axis=1)
    V=Z/norms[:,None]
    t=x[k*128:]
    ct,dt=coeff(t)
    cross=U@V.T
    gram=V@V.T
    K=np.eye(k)*ridge
    rhs=np.zeros((128,k))
    for j in range(degree):
        n=j+1
        K+=np.outer(ct[j],ct[j])*(gram**n)
        rhs+=(B*source_coeff[j][None,:])@(cross**n)*ct[j][None,:]
    D=np.linalg.solve(K,rhs.T).T
    DD=D.T@H@D
    BD=BH@D
    loss=const-np.sum((H@D)*rhs)
    if details:
        return float(loss),V,t,D,K
    gQ=np.zeros((k,k))
    gR=np.zeros((128,k))
    gt=np.zeros(k)
    for j in range(degree):
        n=j+1
        gQ+=n*DD*np.outer(ct[j],ct[j])*(gram**(n-1))
        gR-=2*n*BD*np.outer(source_coeff[j],ct[j])*(cross**(n-1))
        gt+=2*dt[j]*((DD*(gram**n))@ct[j])
        gt-=2*dt[j]*np.sum(BD*source_coeff[j][:,None]*(cross**n),axis=0)
    gv=2*gQ@V+gR.T@U
    gz=(gv-np.sum(gv*V,axis=1)[:,None]*V)/norms[:,None]
    return float(loss),np.concatenate([gz.ravel(),gt])
def save_candidate(x,path):
    loss,V,t,D,K=evaluate(x,True)
    T=V@Uinv
    conv=(T/gamma[None,:])@A
    bias=(T/gamma[None,:])@(b-beta)+t
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    m=phi+t*ndtr(t)
    bias1=c+B@source_mean-D@m
    np.savez(path,conv6_w=conv.reshape(k,128,7,1).astype(np.float64),
             conv6_b=bias.astype(np.float64),fc1_w=D.astype(np.float64),
             fc1_b=bias1.astype(np.float64))
    return {"loss":loss,"relative":loss/const,"condition":np.linalg.cond(K),
            "conv_norm":float(np.linalg.norm(conv)),"fc1_norm":float(np.linalg.norm(D)),
            "t":t.tolist()}
def svd_initial():
    V=vt[:k].copy()
    ts=[]
    D2=B*source_coeff[1][None,:]
    for i in range(k):
        v=V[i]
        d=first@v
        q=D2@((U@v)**2)
        ratio=float(d@H@q/(d@H@d+1e-12))
        if ratio<0:
            V[i]*=-1
            ratio=-ratio
        def ratio_at(t):
            cs,_=coeff(np.array([t]))
            return cs[1,0]/cs[0,0]
        ratio=np.clip(ratio,ratio_at(4.),ratio_at(-1.))
        ts.append(brentq(lambda t:ratio_at(t)-ratio,-1.01,4.01))
    return np.r_[V.ravel(),ts]
def second_atoms(count):
    # Greedy approximation of the SECOND-ORDER WEIGHT TENSOR, not activation data.
    G=R**2
    rhs=(B*source_coeff[1][None,:])@G
    ids=[]
    for _ in range(count):
        if ids:
            K=G[np.ix_(ids,ids)]
            P=np.linalg.solve(K,G[ids,:])
            residual=rhs-rhs[:,ids]@P
            norm=np.maximum(1-np.sum(G[:,ids]*P.T,axis=1),1e-9)
        else:
            residual=rhs
            norm=np.ones(128)
        score=np.sum(residual*(H@residual),axis=0)/norm
        score[ids]=-np.inf
        ids.append(int(np.argmax(score)))
    return U[ids],ids
def initial(kind):
    if kind=="svd":
        return svd_initial()
    if kind=="pairs":
        V=np.concatenate([vt[:8],-vt[:8]],axis=0)
        return np.r_[V.ravel(),np.zeros(16)]
    nlin=int(kind.split("_")[1])
    atoms,ids=second_atoms(k-nlin)
    V=np.concatenate([vt[:nlin],atoms],axis=0)
    return np.r_[V.ravel(),np.r_[np.full(nlin,3.5),np.zeros(k-nlin)]]
'''
Path("/work/tensor_compress.py").write_text(code)
ns={}
exec(code,ns)
x=ns["initial"]("svd")
loss,g=ns["evaluate"](x)
rng=np.random.default_rng(4003)
direction=rng.normal(size=x.size)
direction/=np.linalg.norm(direction)
eps=1e-5
fd=(ns["evaluate"](x+eps*direction)[0]-ns["evaluate"](x-eps*direction)[0])/(2*eps)
print("weight-tensor objective constant",ns["const"])
print("initial objective",loss,"relative",loss/ns["const"])
print("gradient check: analytic",g@direction,"finite difference",fd)

# A provisional affine/SVD design, in case a later operation is interrupted.
z=np.load("/work/folded.npz")
A,b,B,c,gamma,beta=[z[n] for n in ["A","b","B","c","gamma","beta"]]
p=ndtr(beta/gamma)
M=(B*p[None,:])@A
left,s,right=np.linalg.svd(M,full_matrices=False)
K=right[:16]
D=left[:,:16]*s[:16][None,:]
bias=np.full(16,100.,dtype=np.float64)
phi=np.exp(-.5*(beta/gamma)**2)/np.sqrt(2*np.pi)
bias1=c+B@(p*b+gamma*phi)-D@bias
np.savez("/work/linear16.npz",conv6_w=K.reshape(16,128,7,1),conv6_b=bias,fc1_w=D,fc1_b=bias1)
import shutil
shutil.copyfile("/work/linear16.npz","/work/answer.npz")

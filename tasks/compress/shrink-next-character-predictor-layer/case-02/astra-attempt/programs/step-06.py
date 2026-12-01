# WHY: Construct an algebraic, bias-aware weighted SVD using only source weights and weight-Gram formulas.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
w=np.load('/work/source_weights.npz')
geo=np.load('/work/design_geometry.npz')
prior=np.load('/work/prior_geometry.npz')
d=128; rnk=20; P=np.eye(d)-np.ones((d,d))/d
def sym(X): return (X+X.T)*.5
def unittrace(X):
    X=sym(P@X@P)
    return X*(127/np.trace(X))
Cbase=geo['C']
# Fixed robustness terms: isotropic protection and uncertainty along the affine-anchor direction.
C=.98*Cbase+.02*np.trace(Cbase)/127*P+.10*np.outer(geo['mu'],geo['mu'])
C=sym(P@C@P)
ev,U=np.linalg.eigh(C)
keep=ev>1e-10
root=(U[:,keep]*np.sqrt(ev[keep]))@U[:,keep].T
iroot=(U[:,keep]/np.sqrt(ev[keep]))@U[:,keep].T

g=w['l0_ln2_g']; beta=w['l0_ln2_b']
T=P@(g[:,None]*w['l0_mlp_in_w'])
Z=root@T
p=prior['p']
H=w['head_w']-(w['head_w']@p)[:,None]
H=P@(w['lnf_g'][:,None]*H)
Ghead=unittrace((H*p[None,:])@H.T)
Jq=P@(w['l1_ln1_g'][:,None]*w['l1_attn_qkv_w'])
Jm=P@(w['l1_ln2_g'][:,None]*w['l1_mlp_in_w'])
# Equal-trace contributions cover the direct readout and the remaining block's input maps.
G=(P+Ghead+unittrace(Jq@Jq.T)+unittrace(Jm@Jm.T))/4
O=w['l0_mlp_out_w']
Rout=sym(O@G@O.T)

# Analytic Gaussian smoothing of the scalar GELU derivative, expressed entirely
# through column Grams and biases. No quadrature samples or network inputs are used.
anchor=geo['h_anchor']
c=anchor@w['l0_mlp_in_w']+w['l0_mlp_in_b']
K=sym(Z.T@Z)
v=np.maximum(np.diag(K),1e-12)
sd=np.sqrt(v)
corr=np.clip(K/(sd[:,None]*sd[None,:]),-1,1)
t=np.sqrt(1+v); a=c/t
phi=np.exp(-.5*a*a)/np.sqrt(2*np.pi)
coeff=[ndtr(a)+c*phi/(t**3)]
for n in range(1,33):
    order=n+1
    derivative=((-1.)**(order-2))*phi/(t**(order-1))*(
        eval_hermitenorm(order-2,a)-eval_hermitenorm(order,a)/(t*t))
    coeff.append(derivative*(sd**n)/np.sqrt(factorial(n,exact=False)))
D=np.zeros_like(K)
power=np.ones_like(K)
for n,z in enumerate(coeff):
    if n: power=power*corr
    D+=power*np.outer(z,z)
R=sym(Rout*D)
vals,V=np.linalg.eigh(sym(Z@R@Z.T))
idx=np.argsort(vals)[::-1][:rnk]
L=V[:,idx]
An=(iroot@L)/g[:,None]
Bn=L.T@Z
Wnew=An@Bn
bnew=w['l0_mlp_in_b']+anchor@(w['l0_mlp_in_w']-Wnew)
np.savez('/work/algebraic_candidate.npz',A=An.astype(np.float64),B=Bn.astype(np.float64),
         b_in=bnew.astype(np.float64))
np.savez('/work/compression_metric.npz',C=C,root=root,iroot=iroot,T=T,Z=Z,
         G=G,R=R,Rout=Rout,D=D,anchor=anchor,c=c,v=v)
delta=Z-L@(L.T@Z)
retained=np.sum((L.T@Z)**2,axis=0)
print('rank20 sensitivity-Gram fraction',vals[idx].sum()/vals.sum())
print('relative weighted matrix residual',
      np.trace(delta@R@delta.T)/np.trace(Z@R@Z.T))
print('column variance retained percentiles',np.percentile(retained/v,[0,10,25,50,75,90,100]))
print('source bias-anchor percentiles',np.percentile(c,[0,25,50,75,100]))
print('new bias percentiles',np.percentile(bnew,[0,25,50,75,100]))
print('derivative metric diagonal percentiles',np.percentile(np.diag(D),[0,25,50,75,100]))
print('factor norms',np.linalg.norm(An),np.linalg.norm(Bn))
print('anchor equality residual',np.max(np.abs(anchor@Wnew+bnew-c)))

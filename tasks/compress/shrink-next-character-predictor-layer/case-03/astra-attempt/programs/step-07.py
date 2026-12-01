# WHY: Build a weight-only covariance metric and a rank-20 coefficient-tensor initialization.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
d=128; P=np.eye(d)-np.ones((d,d))/d
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
# Fixed general-language design prior, not estimated from network outputs or external data.
letters=np.array([8,1.5,3,4,12,2,2,6,7,.15,.8,4,2,7,7,2,.1,6,6,9,3,1,2,.15,2,.07],float)
letters/=letters.sum()
prior=np.full(65,1e-6)
for i,c in enumerate(vocab):
    if 'a'<=c<='z': prior[i]=.72*letters[ord(c)-97]
    elif 'A'<=c<='Z': prior[i]=.055*(.5/26+.5*letters[ord(c)-65])
    elif c==' ': prior[i]=.16
    elif c=='\n': prior[i]=.035
    elif c in ",.;:!?'-": prior[i]=.03/8
prior/=prior.sum()
E=w['tok_emb']; F=w['pos_emb']
me=prior@E; mf=F.mean(0); mu=me+mf
Ce=E.T@(prior[:,None]*E)-np.outer(me,me)
Fc=F-mf; Cf=Fc.T@Fc/len(F)
C0=Ce+Cf
s1=np.sqrt(np.trace(P@(C0+np.outer(mu,mu))@P)/d+1e-5)
N1=P@np.diag(w['l0_ln1_g'])/s1
C1=N1.T@C0@N1
m1=mu@N1+w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
bq,bk,bv=np.split(w['l0_attn_qkv_b'],3)
Oa=w['l0_attn_proj_w']
T=np.zeros((d,d)); noise=np.zeros((d,d))
mean=mu+m1@V@Oa+bv@Oa+w['l0_attn_proj_b']
alphas=[]
for j in range(4):
    sl=slice(32*j,32*(j+1))
    q=Q[:,sl]; k=K[:,sl]; v=V[:,sl]; o=Oa[sl]
    cq=q.T@C1@q; ck=k.T@C1@k; mq=m1@q+bq[sl]
    svar=(np.trace(cq@ck)+mq@ck@mq)/32
    t=np.arange(1,129,dtype=float)
    # Finite-context concentration proxy, using the Gaussian extreme-value threshold.
    alpha=np.mean(1/t+(1-1/t)*np.maximum(0,1-np.sqrt(2*np.log(t)/max(svar,1e-8))))
    alphas.append(alpha)
    tilt=k.T@C1@v@o/np.sqrt(32)
    T+=(1-alpha)*N1@q@tilt
    mean+=(1-alpha)*mq@tilt
    noise+=alpha*o.T@v.T@C1@v@o
Craw=(np.eye(d)+T).T@C0@(np.eye(d)+T)+noise
s2=np.sqrt(np.trace(P@(Craw+np.outer(mean,mean))@P)/d+1e-5)
mz=mean@P/s2
Cz=P@Craw@P/s2**2
# A small isotropic floor makes the weight surrogate robust to its approximate covariance.
Cz=.97*Cz+.03*np.trace(Cz)/127*P
ev,Z=np.linalg.eigh(P); Z=Z[:,ev>.5]
ev,U=np.linalg.eigh(Z.T@Cz@Z)
L=(U*np.sqrt(np.maximum(ev,1e-10)))@U.T
Li=(U/np.sqrt(np.maximum(ev,1e-10)))@U.T
g=w['l0_ln2_g']; beta=w['l0_ln2_b']; Win=w['l0_mlp_in_w']
hcenter=mz*g+beta
N=L@Z.T@(g[:,None]*Win)
c=hcenter@Win+w['l0_mlp_in_b']
Out=w['l0_mlp_out_w']@P
G=Out@Out.T
S=N.T@N
def coeff(c,v,order):
    s=np.sqrt(1+v); u=c/s
    phi=np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    f=[c*ndtr(u)+v/s*phi, ndtr(u)+c/s**3*phi]
    for n in range(2,order+1):
        f.append((-1.)**n*phi/s**(n-1)*
                 (eval_hermitenorm(n-2,u)-eval_hermitenorm(n,u)/s**2))
    return np.asarray(f)
f=coeff(c,np.diag(S),9)
R=np.zeros_like(G); power=np.ones_like(S)
import math
for k in range(7):
    if k: power*=S
    R+=G*np.outer(f[k+1],f[k+1])*power/math.factorial(k)
ev,U=np.linalg.eigh(N@R@N.T)
U=U[:,-20:][:,::-1]
B=U.T@N
A=(Z@Li@U)/g[:,None]
b=c-hcenter@(A@B)
np.savez('/work/tensor_init.npz',A=A,B=B,b_in=b)
np.savez('/work/tensor_setup.npz',N=N,c=c,G=G,L=L,Li=Li,Z=Z,
         hcenter=hcenter,g=g,U=U,B=B,Cz=Cz,mz=mz,prior=prior,Out=Out)
print('head concentration proxies',alphas)
print('metric scale',s2,'mean norm',np.linalg.norm(mz),'covariance trace',np.trace(Cz))
print('retained tensor-gradient energy',ev[-20:].sum()/ev.sum())
print('rank',np.linalg.matrix_rank(A@B),'bias range',b.min(),b.max())
print('coefficient variance range',np.quantile(np.diag(S),[0,.1,.5,.9,1]))

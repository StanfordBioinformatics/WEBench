# WHY: Build algebraic input geometry and polynomial weight-path tensors for rank-constrained compression.
# No token sequence, network output, or hidden activation is evaluated.
import numpy as np
from scipy.linalg import eigh
vocab="\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
P=np.eye(128)-np.ones((128,128))/128
E=np.asarray(W["tok_emb"],float)
R=np.asarray(W["pos_emb"],float)

# A fixed, coarse English-letter prior from general knowledge; not corpus measurements.
letters=np.array([8,1.5,3,4,12,2,2,6,7,.2,.8,4,2.5,7,8,2,.1,6,6,9,3,1,2,.2,2,.1],float)
letters/=letters.sum()
p=np.zeros(65)
for j,c in enumerate("abcdefghijklmnopqrstuvwxyz"):
    p[vocab.index(c)]=.70*letters[j]
for j,c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    p[vocab.index(c)]=.07*(.5*letters[j]+.5/26)
p[vocab.index(" ")]=.15
p[vocab.index("\n")]=.04
punct={"!":1,"$":.01,"&":.01,"'":4,",":8,"-":.5,".":5,"3":.01,":":3,";":2,"?":1.5}
for c,a in punct.items():
    p[vocab.index(c)]=.04*a/sum(punct.values())
p=.95*p+.05/65
p/=p.sum()
me=p@E
mr=R.mean(0)
CE=(E.T*p)@E-np.outer(me,me)
CR=R.T@R/128-np.outer(mr,mr)
Cbase=P@(CE+CR+np.outer(me+mr,me+mr))@P
Cnorm=Cbase*(128/np.trace(Cbase))

g1=np.asarray(W["l0_ln1_g"],float)
V=np.asarray(W["l0_attn_qkv_w"],float)[:,256:]
J=np.asarray(W["l0_attn_proj_w"],float)
Craw=Cbase.copy()
for j,rho in enumerate([.5,.5,.125,.5]):
    T=(P*g1)@V[:,32*j:32*j+32]@J[32*j:32*j+32,:]
    Craw+=rho*(T.T@Cnorm@T)
offset=(np.asarray(W["l0_ln1_b"],float)@V+
        np.asarray(W["l0_attn_qkv_b"],float)[256:])@J+np.asarray(W["l0_attn_proj_b"],float)
Craw+=np.outer(offset,offset)
Craw=P@Craw@P
Craw+=.025*np.trace(Craw)/127*P
C=Craw*(128/np.trace(Craw))
ev,Rc=eigh(C)
ev,Rc=ev[1:],Rc[:,1:]
L=(Rc*np.sqrt(ev)).T
Linv=Rc/np.sqrt(ev)
g=np.asarray(W["l0_ln2_g"],float)
beta=np.asarray(W["l0_ln2_b"],float)
U=np.asarray(W["l0_mlp_in_w"],float)
b=np.asarray(W["l0_mlp_in_b"],float)
O=np.asarray(W["l0_mlp_out_w"],float)@P
T=L@(g[:,None]*U)
d=b+beta@U
G=O@O.T
diagG=np.diag(G).copy()
gram=T.T@T
v=np.diag(gram).copy()
# Norm-damped quadratic coefficient; determined solely by weight norms.
vbar=float(np.mean(v))
curvature=(1/np.sqrt(2*np.pi))*(1+.5*vbar)/(1+vbar)**1.5
gamma=.035
a=.5+2*curvature*d

# Local tensor-reconstruction metric, all matrix products of frozen weights.
M=(a[:,None]*G)*a[None,:]+4*curvature**2*(G*gram)+gamma*np.diag(diagG)
K=T@M@T.T
lam,Q=eigh((K+K.T)/2)
Q=Q[:,-20:]
T0=Q@(Q.T@T)
A=(Linv@Q)/g[:,None]
B=Q.T@T
b0=d-beta@(A@B)
np.savez("/work/svd_algebraic.npz",A=A.astype(np.float64),B=B.astype(np.float64),b_in=b0.astype(np.float64))
np.savez("/work/algebraic_problem.npz",C=C,L=L,Linv=Linv,T=T,d=d,O=O,G=G,
         diagG=diagG,gram=gram,curvature=curvature,gamma=gamma,
         X=Q,Y=B,g=g,beta=beta,p=p)

print("prior sum",p.sum())
print("input-geometry eigenvalue range",ev[0],ev[-1])
print("column squared-norm quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("constant affine coefficient quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("quadratic coefficient",curvature,"direct-weight regularizer",gamma)
print("local metric rank20 discarded fraction",lam[:-20].sum()/lam.sum())
print("weighted up reconstruction relative error",np.linalg.norm(T-T0)**2/np.linalg.norm(T)**2)
print("linear path reconstruction relative error",
      np.linalg.norm(((T-T0)*a)@O)**2/np.linalg.norm((T*a)@O)**2)
print("initial candidate saved; no behavioral evaluation used")

# WHY: Test common linear reachability using only weight-derived operators and build a fixed merged design.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz"); D=np.load("/work/linear_parts.npz")
L=la.block_diag(D["A_L"],D["B_L"])
U=np.vstack([D["A_U"],D["B_U"]]); f=np.r_[D["A_f"],D["B_f"]]
B=np.column_stack([U,f])
P=la.solve_discrete_lyapunov(L,B@B.T)
e,Q=la.eigh((P+P.T)/2); order=np.argsort(e)[::-1]; e=e[order]; Q=Q[:,order]
print("Joint reachability eigenvalues:",e[:40])
for n in (15,16,18,24,30):
    T=Q[:,:n]
    print("dimension",n,"input residual",la.norm(B-T@(T.T@B)),
          "invariance residual",la.norm(L@T-T@(T.T@L@T)))
np.savez("/work/joint_linear.npz",L=L,U=U,f=f,P=P,e=e,Q=Q)

# First candidate: 30 unchanged nonlinear units, 15 shared near-linear units, 3 zero units.
# Shared coordinates are scaled down so their tanh differs negligibly from identity.
m=15
T=Q[:,:m]; C=T.T@L@T; G=T.T@U; b=T.T@f
scale=0.01
H=48
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
sl=np.arange(30,30+m)
I[2,sl]=scale*G
R[2][np.ix_(sl,sl)]=C
bi[0,sl]=40.0
bi[1,sl]=-40.0
bi[2,sl]=scale*b
offset=0; ar=0
for oi,p in enumerate(("A","B")):
    d=D[p+"_d"]; a=D[p+"_a"]; n=len(d)
    nn=np.arange(offset,offset+n); E=T[ar:ar+len(a)]/scale
    SI=S[p+"_W_ih"].reshape(3,64,8); SR=S[p+"_W_hh"].reshape(3,64,64)
    sbi=S[p+"_b_ih"].reshape(3,64); sbh=S[p+"_b_hh"].reshape(3,64)
    I[:,nn]=SI[:,d]; bi[:,nn]=sbi[:,d]; bh[:,nn]=sbh[:,d]
    for g in range(3):
        R[g][np.ix_(nn,nn)]=SR[g][np.ix_(d,d)]
        R[g][np.ix_(nn,sl)]=SR[g][np.ix_(d,a)]@E
    V[4*oi:4*oi+4,nn]=S[p+"_V"][:,d]
    V[4*oi:4*oi+4,sl]=S[p+"_V"][:,a]@E
    offset+=n; ar+=len(a)
out=dict(W_ih=I.reshape(144,8),W_hh=R.reshape(144,48),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[S["A_c"],S["B_c"]])
np.savez("/work/linear15.npz",**out)
np.savez("/work/answer.npz",**out)
print("Candidate created. Maximum parameter:",max(abs(v).max() for v in out.values()))

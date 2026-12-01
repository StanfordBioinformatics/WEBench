# WHY: Derive exact coefficient identities and interval certificates over the entire box;
# no network is evaluated at any particular input.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1,b1,W2,b2,W3,b3 = [S[k] for k in
    ("src_W1","src_b1","src_W2","src_b2","src_W3","src_b3")]
lo,hi = S["box_lo"],S["box_hi"]
def affine_bounds(M,b,l,u):
    return (np.maximum(M,0)@l + np.minimum(M,0)@u+b,
            np.maximum(M,0)@u + np.minimum(M,0)@l+b)
def abs_bounds(l,u):
    return np.where(l*u<=0,0,np.minimum(np.abs(l),np.abs(u))),np.maximum(np.abs(l),np.abs(u))
qidx=np.array([0,7,2,9,6,8])
qscale=np.array([2.,4.,8.,8.,4.,1.])
Q=W1[qidx]/qscale[:,None]
q=b1[qidx]/qscale
ql,qu=affine_bounds(Q,q,lo,hi)
l1,u1=affine_bounds(W1,b1,lo,hi)
assert l1[8]>0 and u1[10]<0

# p = [|q0|,...,|q4|,q0,...,q4,q5].
H1=np.zeros((12,11))
groups1=[(0,0,2.),(5,0,-4.),(1,1,-1.),(7,1,4.),
         (2,2,8.),(3,2,-4.),(4,3,-1.),(9,3,8.),
         (6,4,4.),(11,4,-.5)]
for i,k,a in groups1:
    assert np.array_equal(W1[i],a*Q[k]) and b1[i]==a*q[k]
    H1[i,k]=abs(a)/2
    H1[i,5+k]=a/2
H1[8,10]=1
al,au=abs_bounds(ql[:5],qu[:5])
pl=np.r_[al,ql]
pu=np.r_[au,qu]
B2=W2@H1
sl,su=affine_bounds(B2,b2,pl,pu)
assert np.all(sl[[0,7,9]]>0) and su[6]<0
groups2=[(1,11,1.),(2,5,.5),(4,10,.125),(12,13,.5),
         (3,None,None),(8,None,None),(14,None,None)]
inds=np.array([v[0] for v in groups2])
H2=np.zeros((15,18))
d2=np.zeros(15)
for k,(i,j,a) in enumerate(groups2):
    H2[i,k]=.5
    H2[i,7:]=.5*B2[i]
    d2[i]=.5*b2[i]
    if j is not None:
        assert np.array_equal(B2[j],-a*B2[i]) and b2[j]==-a*b2[i]
        H2[j,k]=.5*a
        H2[j,7:]=-.5*a*B2[i]
        d2[j]=-.5*a*b2[i]
for i in [0,7,9]:
    H2[i,7:]=B2[i]
    d2[i]=b2[i]
C3=W3@H2
d3=W3@d2+b3
assert np.array_equal(C3[1],-C3[4]) and d3[1]==-d3[4]

h2l=np.maximum(sl,0)
h2u=np.maximum(su,0)
z3l,z3u=affine_bounds(W3,b3,h2l,h2u)
assert z3l[0]>0 and z3u[2]<0
Bmin=273-2*z3u[0]
head_margin=3*Bmin+2*z3l[3]
assert Bmin>0 and head_margin>0

np.set_printoptions(precision=6,linewidth=180,suppress=True)
print("q affine coefficients:\n",np.c_[Q,q])
print("q interval bounds:\n",np.c_[ql,qu])
print("First-layer stable preactivation bounds (units 8,10):\n",np.c_[l1,u1][[8,10]])
print("Second-layer coefficients [p, constant]:\n",np.c_[B2,b2])
print("Second-layer preactivation bounds:\n",np.c_[sl,su])
print("Third-layer preactivation bounds:\n",np.c_[z3l,z3u])
print("Third-layer coefficients [abs(second groups), p, constant]:\n",np.c_[C3,d3])
print("Head: B lower bound =",Bmin,"; redundant-logit margin bound =",head_margin)
np.savez("/work/reduction.npz",Q=Q,q=q,H1=H1,B2=B2,H2=H2,d2=d2,
         C3=C3,d3=d3,inds=inds,ql=ql,qu=qu,pl=pl,pu=pu,sl=sl,su=su,
         z3l=z3l,z3u=z3u)

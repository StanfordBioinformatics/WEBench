# WHY: Construct the target from algebraic identities and domain bounds, with no behavioral fitting.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz')
E=np.load('/work/algebra.npz')
B,Q,d=E['B'],E['Q'],E['d']
lo,hi=D['box_lo'],D['box_hi']
eps=2.0**-44

# Layer 2's ideal features:
# |u|/8, |v|/2, |w|/4, |t|/4, T(s/4),
# x0/4+1/4, x1/8+1/2, x2/4+1/2.
R=np.vstack([Q[0]/8,Q[1]/2,Q[2]/4,Q[3]/4,Q[4]/4,
             [1/4,0,0],[0,1/8,0],[0,0,1/4]])
r=np.array([d[0]/8,d[1]/2,d[2]/4,d[3]/4,d[4]/4,1/4,1/2,1/2])
J=np.zeros((10,9))
J[np.arange(4),np.arange(4)]=[8,2,4,4]
J[6,5]=4; J[6,8]=-1
J[7,6]=8; J[7,8]=-4
J[8,7]=4; J[8,8]=-2
J[9,8]=1
# All uses of |s| and |s-4| occur as their difference.
assert np.array_equal(B[:,4],-B[:,5])
# |s|-|s-4| = 4*T(s/4) + x0+2*x1-3.5 on the box.
J[4]=J[6]+2*J[7]
J[4,4]+=4; J[4,8]-=3.5
C=B@J

# Verify exact opposites and shifted affine preactivations.
assert np.array_equal(B[7],-B[4])
assert np.array_equal(B[11],-B[5])
assert np.array_equal(B[12],-8*B[3])
assert np.array_equal(B[13],-4*B[2])
u=np.zeros(10); u[6:9]=Q[0]; u[9]=d[0]
one=np.zeros(10); one[-1]=1
assert np.array_equal(B[0],-u+1.75*one)
assert np.array_equal(B[6],-2*u-5.5*one)
assert np.array_equal(B[9],-u+7*one)
assert E['maxs'][8]<0 and E['mins'][9]>0 and E['mins'][10]>0

# The residual affine-in-features contribution to output 0.
L=4*B[5]-B[1]-B[10]+2*one
Lexpected=np.array([-5,0,-2,-4,0,0,-4,-4,3,-.5])
assert np.array_equal(L,Lexpected)
lmin=np.inf; lmax=-np.inf
for signs in E['regions']:
    p=L[:6]@(signs[:,None]*Q)+L[6:9]
    e=L[:6]@(signs*d)+L[9]
    kw=dict(A_ub=-signs[:,None]*Q,b_ub=signs*d,
            bounds=list(zip(lo,hi)),method='highs')
    mn=linprog(p,**kw); mx=linprog(-p,**kw)
    assert mn.success and mx.success
    lmin=min(lmin,mn.fun+e); lmax=max(lmax,-mx.fun+e)

# Seven preactivations, already normalized for the final triangle layer.
F=np.zeros((7,9))
den=np.array([8.,16.,8.,32.,16.])
F[:5]=C[[1,2,3,4,5]]/den[:,None]
# -8 R(1.75-u)+8 R(-u-2.75)+4(7-u)
# = 18*T((u+2.75)/4.5)+3 throughout the box.
F[5]=(u@J+2.75*J[9])/4.5
F[6]=(L@J)/256
F[6,-1]+=.5
A3=np.zeros((14,8)); b3=np.zeros(14)
A3[:7]=F[:,:8]; b3[:7]=F[:,-1]
b3[7:]=1
V=np.array([[-8,0,-32,-16,-32,0,256],
            [0,-32,0,32,-64,18,0]],float)
c=np.array([-128.,2.])
ans=dict(A1=eps*np.eye(3),b1=np.zeros(3),
         A2=R/eps,b2=r,
         A3=A3,b3=b3,
         A4=eps*np.eye(7),b4=np.zeros(7),
         A5=np.eye(7)/eps,b5=np.zeros(7),V=V,c=c)
for k,v in ans.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e15
np.savez('/work/answer.npz',**ans)

# Analytic error bound from the two near-identity nonlinearities.
dx=eps*np.maximum(np.abs(lo),np.abs(hi))**2
df=np.abs(F[:,:8])@(np.abs(R)@dx)
fmax=np.r_[np.maximum(np.abs(E['mins'][[1,2,3,4,5]]),
                      np.abs(E['maxs'][[1,2,3,4,5]]))/den,
           35/18,max(abs(lmin/256+.5),abs(lmax/256+.5))]
error_bound=np.abs(V)@(df+eps*(fmax+df)**2)
np.savez('/work/conversion_design.npz',R=R,r=r,J=J,C=C,F=F,L=L,
         eps=eps,fmax=fmax,error_bound=error_bound,lmin=lmin,lmax=lmax)
print("Algebraic identity checks passed.")
print("LP bounds for affine residual L:",lmin,lmax)
print("Normalized final preactivation magnitude bounds:",fmax)
print("Real-arithmetic approximation error bound per output:",error_bound)
print("Largest submitted weight:",max(np.max(np.abs(a)) for a in ans.values()))
print("Wrote /work/answer.npz")

# WHY: Correct the algebraic bias omission, verify exact symbolic equivalence,
# construct the target, and bound approximation error over the whole box.
import numpy as np
import sympy as sp
S=np.load('/work/source_arrays.npz')
D={k:v.copy() for k,v in np.load('/work/reduction.npz').items()}
D['t'][8]-=1.0
M=lambda a:sp.Matrix([[sp.Rational(float(v)) for v in row] for row in np.atleast_2d(a)])
Q=M(D['Q']); q=M(D['q']).T; T=M(D['T']); t=M(D['t']).T
B=M(D['B']); offset=M(D['offset']).T
f=sp.Matrix(sp.symbols('f0:9')); r=Q*f+q; a=sp.symbols('a0:7')
hh=sp.Matrix([(r[0]+a[0])/2,(r[1]+a[2])/2,(r[2]+a[3])/2,
             (r[3]+a[4])/2,(r[4]+4*a[5])/2,(r[5]+a[6])/2,
             r[0]-sp.Rational(9,2)+a[1],(-r[4]+4*a[5])/2,
             0,r[9],r[10],(-r[5]+a[6])/2,
             4*(-r[3]+a[4]),2*(-r[2]+a[3])])
tt=T*f+t
residual=M(S['src_V'])*hh+M(S['src_c']).T-B*sp.Matrix([*a,tt[7],tt[8]])-offset
assert all(sp.expand(v)==0 for v in residual)
print("Corrected symbolic identity: exact.")

eps=2.0**-48; delta=2.0**-47
shift=np.array([1.,3.,2.]); scale=16.0
A1=np.zeros((4,3)); A1[:3]=eps*np.eye(3)
A2=np.zeros((10,4)); b2=np.zeros(10)
A2[:6,:3]=D['H']/(scale*eps); b2[:6]=D['h']/scale
A2[6:9,:3]=np.eye(3)/(scale*eps); b2[6:9]=shift/scale
A3=np.zeros((18,10)); b3=np.zeros(18)
A3[:9,:9]=delta*scale*D['T']
b3[:9]=delta*(D['t']-D['T']@np.r_[np.zeros(6),shift])
b3[9:]=1.0
out={'A1':A1,'b1':np.zeros(4),'A2':A2,'b2':b2,'A3':A3,'b3':b3,
     'A4':np.eye(9),'b4':np.zeros(9),'A5':np.eye(9),'b5':np.zeros(9),
     'V':D['B']/delta,'c':D['offset']}
assert all(v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e15
           for v in out.values())
np.savez('/work/answer.npz',**out)
D.update(eps=np.array(eps),delta=np.array(delta),shift=shift)
np.savez('/work/reduction_corrected.npz',**D)

def bounds(A,b,l,u):
    return np.maximum(A,0)@l+np.minimum(A,0)@u+b, np.maximum(A,0)@u+np.minimum(A,0)@l+b
lo,hi=S['box_lo'],S['box_hi']
hl,hu=bounds(D['H'],D['h'],lo,hi)
al=np.where(hl>0,hl,np.where(hu<0,-hu,0.))
au=np.maximum(abs(hl),abs(hu))
fl=np.r_[al,lo]; fu=np.r_[au,hi]
tl,tu=bounds(D['T'],D['t'],fl,fu)

# sin(z)^2 <= z^2, so Snake changes the effective input by at most dx.
dx=eps*np.maximum(abs(lo),abs(hi))**2
df=np.r_[np.abs(D['H'])@dx,dx]
dt=np.abs(D['T'])@df
mag=np.maximum(abs(tl),abs(tu))+dt
err=np.abs(D['B'])@(dt+delta*mag**2)
assert np.all(tl[7:]-dt[7:]>0)
triangle_lo=np.r_[(hl-np.abs(D['H'])@dx)/scale,(lo+shift-dx)/scale]
triangle_hi=np.r_[(hu+np.abs(D['H'])@dx)/scale,(hi+shift+dx)/scale]
assert np.all(triangle_lo>-1) and np.all(triangle_hi<1)
assert np.all(triangle_lo[6:]>0)
assert np.max(delta*mag)<1
print("Affine argument bounds:\n",np.c_[tl,tu])
print("Real-arithmetic smooth-approximation error bounds:",err)
print("First triangle argument interval envelope:",triangle_lo.min(),triangle_hi.max())
print("Last triangle argument magnitude bound:",np.max(delta*mag))
print("Largest submitted weight:",max(np.max(abs(v)) for v in out.values()))
print("Saved /work/answer.npz")

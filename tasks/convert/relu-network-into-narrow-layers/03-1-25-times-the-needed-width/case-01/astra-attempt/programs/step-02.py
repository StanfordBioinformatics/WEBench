# WHY: Derive an exact algebraic reduction from the weights, certify stable units
# by box bounds, and write the target using the stated small-scale mechanism.
import numpy as np
import sympy as sp

S = np.load('/work/source_arrays.npz')
R = lambda a: sp.Matrix([[sp.Rational(float(v)) for v in row] for row in np.atleast_2d(a)])
W1 = R(S['src_W1']); b1 = R(S['src_b1']).T
W2 = R(S['src_W2']); b2 = R(S['src_b2']).T
Vs = R(S['src_V']); cs = R(S['src_c']).T

# Six canonical hyperplanes. These are derived from proportional source rows.
H = sp.Matrix([[1,2,1],[-1,0,1],[-1,0,1],
               [1,1,0],[1,2,0],[1,2,0]])
h = sp.Matrix([-2, sp.Rational(1,4), 1, sp.Rational(-1,2),
               sp.Rational(1,2), sp.Rational(-7,2)])
# f = (|H_0 x+h_0|,...,|H_5 x+h_5|,x_0,x_1,x_2).
P = sp.zeros(11,9)
p = sp.zeros(11,1)
pairs = {0:(0,4),1:(1,4),2:(2,2),3:(2,-1),4:(0,-1),
         5:(3,-4),6:(1,-1),7:(3,2),9:(4,1),10:(5,1)}
for i,(j,s) in pairs.items():
    assert W1.row(i) == s*H.row(j) and b1[i] == s*h[j]
    P[i,j] = sp.Rational(abs(s),2)
    P[i,6:9] = sp.Rational(s,2)*H.row(j)
    p[i] = sp.Rational(s,2)*h[j]
P[8,6:9] = W1.row(8)
p[8] = b1[8]
Q = W2*P
q = W2*p+b2

lo, hi = S['box_lo'], S['box_hi']
def affine_bounds(A,b,l,u):
    A=np.asarray(A,dtype=float); b=np.asarray(b,dtype=float).reshape(-1)
    return np.maximum(A,0)@l+np.minimum(A,0)@u+b, np.maximum(A,0)@u+np.minimum(A,0)@l+b

hl,hu=affine_bounds(H,h,lo,hi)
al=np.where(hl>0,hl,np.where(hu<0,-hu,0))
au=np.maximum(np.abs(hl),np.abs(hu))
fl=np.r_[al,lo]; fu=np.r_[au,hi]
first_stable=affine_bounds(S['src_W1'][8:9],S['src_b1'][8:9],lo,hi)
ql,qu=affine_bounds(Q,q,fl,fu)
assert first_stable[0][0]>0
assert qu[8]<0 and ql[9]>0 and ql[10]>0
print("First-layer stable unit 8 bounds:", first_stable)
print("Second-layer stable bounds (zero-indexed):",
      {i:(ql[i],qu[i]) for i in [8,9,10]})
print("Reduced second preactivations [coefficients | constant]:")
print(Q.row_join(q))

# Exact source row identities.
assert Q.row(6)==2*Q.row(0) and q[6]==2*q[0]-9
assert Q.row(9)==Q.row(0) and q[9]==q[0]+sp.Rational(21,4)
for i,j,s in [(7,4,-1),(11,5,-1),(12,3,-8),(13,2,-4)]:
    assert Q.row(i)==s*Q.row(j) and q[i]==s*q[j]

# Seven absolute values, followed by two strictly positive affine carriers.
T=sp.zeros(9,9); t=sp.zeros(9,1)
for k,i,scale in [(0,0,1),(1,0,1),(2,1,1),(3,2,1),
                  (4,3,1),(5,4,sp.Rational(1,4)),(6,5,1)]:
    T[k,:]=scale*Q.row(i); t[k]=scale*q[i]
t[1]-=sp.Rational(9,2)
T[7,:]=-Q.row(1)+4*Q.row(5)-Q.row(10)
t[7]=-q[1]+4*q[5]-q[10]+2+128
T[8,:]=4*Q.row(0)
t[8]=4*q[0]+3+32
B=sp.Matrix([[0,0,-1,0,-4,-2,-2,1,0],
             [-4,4,0,-2,0,4,-4,0,1]])
offset=sp.Matrix([-128,-32])

# Verify the output reduction symbolically using abstract ReLU/absolute symbols.
a0,a45,a1,a2,a3,a4,a5=sp.symbols('a0 a45 a1 a2 a3 a4 a5')
ff=sp.Matrix(sp.symbols('f0:9'))
rr=Q*ff+q
hh=sp.zeros(14,1)
hh[0]=(rr[0]+a0)/2
hh[1]=(rr[1]+a1)/2
hh[2]=(rr[2]+a2)/2
hh[3]=(rr[3]+a3)/2
hh[4]=(rr[4]+4*a4)/2
hh[5]=(rr[5]+a5)/2
hh[6]=rr[0]-sp.Rational(9,2)+a45
hh[7]=(-rr[4]+4*a4)/2
hh[8]=0; hh[9]=rr[9]; hh[10]=rr[10]
hh[11]=(-rr[5]+a5)/2
hh[12]=4*(-rr[3]+a3)
hh[13]=2*(-rr[2]+a2)
tt=T*ff+t
gg=sp.Matrix([a0,a45,a1,a2,a3,a4,a5,tt[7],tt[8]])
assert all(sp.expand(v)==0 for v in Vs*hh+cs-B*gg-offset)
tl,tu=affine_bounds(T,t,fl,fu)
assert np.all(tl[7:]>0)
print("Target affine preactivation bounds:", np.c_[tl,tu])
print("Symbolic output identity verified.")

# First triangle computes six normalized absolute features and three shifted inputs.
eps=2.0**-48
delta=2.0**-47
normalizer=16.0
shift=np.array([1.,3.,2.])
A1=np.zeros((4,3)); A1[:3]=eps*np.eye(3)
bb1=np.zeros(4)
A2=np.zeros((10,4)); bb2=np.zeros(10)
A2[:6,:3]=np.asarray(H,dtype=float)/(normalizer*eps)
bb2[:6]=np.asarray(h,dtype=float).ravel()/normalizer
A2[6:9,:3]=np.eye(3)/(normalizer*eps)
bb2[6:9]=shift/normalizer
Tf=np.asarray(T,dtype=float); tf=np.asarray(t,dtype=float).ravel()
feature_shift=np.r_[np.zeros(6),shift]
A3=np.zeros((18,10)); bb3=np.zeros(18)
A3[:9,:9]=delta*normalizer*Tf
bb3[:9]=delta*(tf-Tf@feature_shift)
bb3[9:]=1.0
out={
    'A1':A1,'b1':bb1,'A2':A2,'b2':bb2,
    'A3':A3,'b3':bb3,'A4':np.eye(9),'b4':np.zeros(9),
    'A5':np.eye(9),'b5':np.zeros(9),
    'V':np.asarray(B,dtype=float)/delta,
    'c':np.asarray(offset,dtype=float).ravel()
}
assert all(np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e15 for v in out.values())
np.savez('/work/answer.npz',**out)
np.savez('/work/reduction.npz',H=np.asarray(H,dtype=float),h=np.asarray(h,dtype=float).ravel(),
         P=np.asarray(P,dtype=float),p=np.asarray(p,dtype=float).ravel(),
         Q=np.asarray(Q,dtype=float),q=np.asarray(q,dtype=float).ravel(),
         T=Tf,t=tf,B=np.asarray(B,dtype=float),offset=np.asarray(offset,dtype=float).ravel(),
         eps=eps,delta=delta,shift=shift)
print("Wrote /work/answer.npz. Maximum weight magnitude:",
      max(np.max(np.abs(v)) for v in out.values()))

# WHY: Diagnose a failed symbolic identity using weight algebra only.
import numpy as np
import sympy as s
D=np.load('/work/source_arrays.npz')
M=lambda a:s.Matrix([[s.Rational(float(v)) for v in row] for row in np.atleast_2d(a)])
W1=M(D['src_W1']); b1=M(D['src_b1']).T
W2=M(D['src_W2']); b2=M(D['src_b2']).T
V=M(D['src_V']); c=M(D['src_c']).T
H=s.Matrix([[1,2,1],[-1,0,1],[-1,0,1],[1,1,0],[1,2,0],[1,2,0]])
h=s.Matrix([-2,s.Rational(1,4),1,s.Rational(-1,2),s.Rational(1,2),s.Rational(-7,2)])
P=s.zeros(11,9); p=s.zeros(11,1)
for i,(j,k) in {0:(0,4),1:(1,4),2:(2,2),3:(2,-1),4:(0,-1),5:(3,-4),
                6:(1,-1),7:(3,2),9:(4,1),10:(5,1)}.items():
    P[i,j]=s.Rational(abs(k),2); P[i,6:9]=s.Rational(k,2)*H.row(j); p[i]=s.Rational(k,2)*h[j]
P[8,6:9]=W1.row(8); p[8]=b1[8]
Q=W2*P; q=W2*p+b2
f=s.Matrix(s.symbols('f0:9')); r=Q*f+q
a=s.symbols('a0:7')
hh=s.Matrix([(r[0]+a[0])/2,(r[1]+a[2])/2,(r[2]+a[3])/2,
             (r[3]+a[4])/2,(r[4]+4*a[5])/2,(r[5]+a[6])/2,
             r[0]-s.Rational(9,2)+a[1],(-r[4]+4*a[5])/2,
             0,r[9],r[10],(-r[5]+a[6])/2,
             4*(-r[3]+a[4]),2*(-r[2]+a[3])])
expected=s.Matrix([-a[2]-4*a[4]-2*a[5]-2*a[6]-r[1]+4*r[5]-r[10]+2,
                   -4*a[0]+4*a[1]-2*a[3]+4*a[5]-4*a[6]+4*r[0]+3])
print("Direct source expression:", [s.expand(v) for v in V*hh+c])
print("Expected expression:", [s.expand(v) for v in expected])
print("Difference:", [s.expand(v) for v in V*hh+c-expected])
T=s.zeros(9,9); t=s.zeros(9,1)
for k,i,scale in [(0,0,1),(1,0,1),(2,1,1),(3,2,1),(4,3,1),(5,4,s.Rational(1,4)),(6,5,1)]:
    T[k,:]=scale*Q.row(i); t[k]=scale*q[i]
t[1]-=s.Rational(9,2)
T[7,:]=-Q.row(1)+4*Q.row(5)-Q.row(10)
t[7]=-q[1]+4*q[5]-q[10]+2+128
T[8,:]=4*Q.row(0); t[8]=4*q[0]+3+32
B=s.Matrix([[0,0,-1,0,-4,-2,-2,1,0],[-4,4,0,-2,0,4,-4,0,1]])
offset=s.Matrix([-128,-32])
tt=T*f+t
gg=s.Matrix([*a,tt[7],tt[8]])
print("Target-expression difference:", [s.expand(v) for v in B*gg+offset-expected])
print("T:",T,"t:",t)
np.savez('/work/reduction.npz',H=np.array(H,float),h=np.array(h,float).ravel(),
         P=np.array(P,float),p=np.array(p,float).ravel(),Q=np.array(Q,float),q=np.array(q,float).ravel(),
         T=np.array(T,float),t=np.array(t,float).ravel(),B=np.array(B,float),
         offset=np.array(offset,float).ravel())

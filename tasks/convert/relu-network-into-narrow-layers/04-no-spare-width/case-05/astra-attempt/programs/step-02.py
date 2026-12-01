# WHY: Verify the proposed reduction symbolically from weights and compute box bounds;
# no network is evaluated at any input.
import numpy as np
import sympy as sp
S = np.load("/work/source_weights.npz")
R = sp.Rational
def SM(a):
    return sp.Matrix(np.asarray(a).tolist()).applyfunc(lambda v: R(float(v)))
x = sp.Matrix(sp.symbols("x0:5"))
W1,b1,W2,b2,W3,b3,V,c = [SM(S[k]) for k in
    ["src_W1","src_b1","src_W2","src_b2","src_W3","src_b3","src_V","src_c"]]
z = W1*x+b1
r0,r1,r2,r3,r7,t,r10 = [z[i] for i in [0,1,2,3,7,6,10]]
for i,expr in [(4,-r0/4),(11,-r1),(9,-r2),(5,-r3),(8,-4*r7),
               (12,2*(t-5)),(13,t+R(11,2))]:
    assert sp.expand(z[i]-expr)==0
u0,u1,u2,u3,u7,ut,ut5,T = sp.symbols("u0 u1 u2 u3 u7 ut ut5 T")
H1 = sp.zeros(14,1)
for i,j,r,u,k in [(0,4,r0,u0,R(1,4)),(1,11,r1,u1,1),
                   (2,9,r2,u2,1),(3,5,r3,u3,1),(7,8,r7,u7,4)]:
    H1[i]=(u+r)/2
    H1[j]=k*(u-r)/2
H1[6]=(ut+t)/2
H1[12]=ut5+t-5
H1[13]=t+R(11,2)
H1[10]=r10
Z2 = (W2*H1+b2).applyfunc(
    lambda e: sp.expand(e.subs(ut,ut5+t+5*T-5)))
assert all(not e.has(ut5) for e in Z2)
q = sp.Matrix([u0/16,u1/8,u2/32,u3/4,u7/16,T,
               (r0+16)/32,(r3+4)/8,r10/32])
B = sp.Matrix([
    [0,0,0,-32,-64,0,-32,0,0],
    [-16,0,-8,0,0,0,-32,0,0],
    [0,0,32,0,-64,0,0,128,0],
    [0,0,4,0,0,0,0,-16,0],
    [0,0,0,0,128,0,-128,64,0],
    [0,0,0,0,64,0,0,0,-64],
    [0,0,0,32,-64,0,32,0,0],
    [-4,4,0,0,0,5,0,0,0]])
d = sp.Matrix([34,R(35,2),-64,R(31,4),4,13,66,R(91,4)])
w = B*q+d
a0,a1,a2,a5,a6,a9,d4,d11 = w
a8 = 4*u1+16*r3+40*T-268
expected_Z2 = sp.Matrix([a0,a1,a2,-a2/2,d4,a5,a6,-2*a0,
                         a8,a9,-a9/2,d11,-a6/4,-2*a1])
assert all(sp.expand(e)==0 for e in Z2-expected_Z2)

# Interval arithmetic on affine forms, not point evaluations.
lo,hi = S["box_lo"],S["box_hi"]
def aff_bounds(M,b,l,h):
    Mp,Mn=np.maximum(M,0),np.minimum(M,0)
    return Mp@l+Mn@h+b, Mp@h+Mn@l+b
zlo,zhi=aff_bounds(S["src_W1"],S["src_b1"],lo,hi)
assert zlo[10]>0 and zlo[13]>0
print("First-layer affine ranges:")
for i in [0,1,2,3,7,6,10,13]:
    print(i, (zlo[i],zhi[i]))
assert zlo[6]>=-5 and zhi[6]<=10  # validity interval of the triangle identity
Q=np.zeros((9,5)); qb=np.zeros(9)
for row,src,scale,shift in [(0,0,16,0),(1,1,8,0),(2,2,32,0),
                           (3,3,4,0),(4,7,16,0),(5,6,5,0),
                           (6,0,32,16),(7,3,8,4),(8,10,32,0)]:
    Q[row]=S["src_W1"][src]/scale
    qb[row]=(S["src_b1"][src]+shift)/scale
qlinlo,qlinhi=aff_bounds(Q,qb,lo,hi)
qlo=np.zeros(9); qhi=np.ones(9)
qhi[:5]=np.maximum(abs(qlinlo[:5]),abs(qlinhi[:5]))
qlo[6:]=qlinlo[6:]; qhi[6:]=qlinhi[6:]
assert np.all(qhi[:5]<1)
assert np.all(qlo[6:]>0) and np.all(qhi[6:]<1)
Bn,dn=np.array(B,dtype=float),np.array(d,dtype=float).ravel()
wlo,whi=aff_bounds(Bn,dn,qlo,qhi)
a8_hi=4*max(abs(zlo[1]),abs(zhi[1]))+16*zhi[3]+40-268
assert a8_hi<0 and wlo[6]>0 and wlo[7]>0
print("Second-layer row 8 upper bound:",a8_hi)
print("Reduced second-layer bounds [a0,a1,a2,a5,a6,a9,d4,d11]:")
print(np.column_stack([wlo,whi]))

# Symbolically reduce the second and third ReLU layers.
a0,a1,a2,a5,a6,a9,d4,d11 = sp.symbols("a0 a1 a2 a5 a6 a9 d4 d11")
v0,v1,v2,v5,v6,v9 = sp.symbols("v0 v1 v2 v5 v6 v9")
H2=sp.Matrix([(v0+a0)/2,(v1+a1)/2,(v2+a2)/2,(v2-a2)/4,d4,
              (v5+a5)/2,(v6+a6)/2,v0-a0,0,(v9+a9)/2,
              (v9-a9)/4,d11,(v6-a6)/8,v1-a1])
Z3=(W3*H2+b3).applyfunc(sp.expand)
p0=v1+a1-d4/2-v6/4+R(79,2)
p1=-v2/2+2*v5+2*a5+v9/2+R(205,2)
p3=-v0-a0/2+2*d11-R(85,2)
p4=a0/2-v9/2+6
p6=-v1-a1+v5+a5-1
assert Z3==sp.Matrix([p0,p1,-p0/2,p3,p4,-p4/2,p6,-2*p6]).applyfunc(sp.expand)
p1_lower=102.5-0.5*max(abs(wlo[2]),abs(whi[2]))
assert p1_lower>0
print("Third-layer row 1 lower bound:",p1_lower)
print("Five reduced third-layer preactivations:")
for name,e in zip(["p0","p1","p3","p4","p6"],[p0,p1,p3,p4,p6]):
    print(name,"=",e)

p0,p1,p3,p4,p6,j0,j3,j4,j6=sp.symbols("p0 p1 p3 p4 p6 j0 j3 j4 j6")
H3=sp.Matrix([(j0+p0)/2,p1,(j0-p0)/4,(j3+p3)/2,
              (j4+p4)/2,(j4-p4)/4,(j6+p6)/2,j6-p6])
Y=(V*H3+c).applyfunc(sp.expand)
expected_Y=sp.Matrix([2*j0-2*p1-2*j4+3,
                       p1+j3+p3+j4-1,
                       j0-j3/2-p3/2-2*j4+1,
                       -p0+j3+p3-j6-2])
assert Y==expected_Y
print("Reduced head:",list(Y))
np.savez("/work/reduction.npz",B=Bn,d=dn,Q=Q,qb=qb,qlo=qlo,qhi=qhi,
         wlo=wlo,whi=whi)
print("All symbolic identities verified.")

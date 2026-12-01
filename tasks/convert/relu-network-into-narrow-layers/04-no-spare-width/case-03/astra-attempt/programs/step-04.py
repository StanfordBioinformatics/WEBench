# WHY: Construct target weights from exact symbolic identities, not behavioral fitting.
import numpy as np, sympy as sp
D=np.load("/work/source_arrays.npz"); E=np.load("/work/algebra1.npz")
R=sp.Rational
def SM(a): return sp.Matrix(a).applyfunc(R)
F=SM(E["F2"]); T=SM(E["T1"]); d=SM(E["d1"])
W3=SM(D["src_W3"]); sb3=SM(D["src_b3"])
SV=SM(D["src_V"]); sc=SM(D["src_c"])

# Layer 1: five scaled absolute values, one two-hinge triangle, five affine carriers.
A1=sp.zeros(11,5); b1=sp.zeros(11,1)
for slot,old,scale in [(0,0,4),(1,1,4),(2,2,4),(4,4,8),(5,6,4)]:
    A1[slot,:]=T[old,:]/scale; b1[slot]=d[old]/scale
A1[3,0]=R(2,5); A1[3,2]=R(2,5)
xshift=sp.Matrix([3,1,1,1,3])
xscale=sp.Matrix([8,4,8,4,8])
for j in range(5):
    A1[6+j,j]=1/xscale[j]; b1[6+j]=xshift[j]/xscale[j]

# Every second-layer preactivation = U*g1+v in exact arithmetic.
U=sp.zeros(13,11); v=F[:,-1].copy()
assert F[:,3] == -F[:,5]
for slot,old,scale in [(0,0,4),(1,1,4),(2,2,4),(4,4,8),(5,6,4)]:
    U[:,slot]=scale*F[:,old]
k=F[:,3]
U[:,3]=-R(5,2)*k
L=F[:,7:12].copy()
L[:,0]-=k; L[:,2]-=k
v+=R(5,2)*k-L*xshift
for j in range(5): U[:,6+j]=L[:,j]*xscale[j]

# Verify the first-stage symbolic substitution.
gg=sp.Matrix(sp.symbols("g0:11")); aa=sp.Matrix(sp.symbols("a0:7"))
xx=sp.Matrix(sp.symbols("x0:5")); tri=sp.Symbol("tri")
gformal=sp.Matrix([aa[0]/4,aa[1]/4,aa[2]/4,tri,aa[4]/8,aa[6]/4]
                 +[(xx[j]+xshift[j])/xscale[j] for j in range(5)])
original=F*sp.Matrix(list(aa)+list(xx)+[1])
original=original.subs(aa[3],aa[5]+R(5,2)-xx[0]-xx[2]-R(5,2)*tri)
assert all(sp.expand(z)==0 for z in original-U*gformal-v)

# The other source layer-2 units are signed copies or affine functions of this basis.
C=U.row_join(v); one=sp.zeros(1,12); one[0,-1]=1
for i,j,s in [(5,1,-R(1,2)),(8,4,-1),(9,3,-4),(12,7,-1)]:
    assert C[i,:] == s*C[j,:]
assert C[6,:] == (C[0,:]-52*one)/4
assert C[10,:] == (C[0,:]-28*one)/2
base=[0,1,2,3,4,7,11]
scales=[48,16,32,8,8,32,64]
offsets=[52,0,0,0,0,0,0]
Q=sp.Matrix.vstack(*[U[i,:]/s for i,s in zip(base,scales)])
qb=sp.Matrix([(v[i]-o)/s for i,s,o in zip(base,scales,offsets)])
eps=R(1,2**46)
A2=eps*Q; b2=eps*qb
A3=sp.eye(7); b3=sp.zeros(7,1)

# Layer 4; in the identity limit these are:
# triangle((p0-52)/24), |p1|/16, |p3|/8, |p4|/8, |p7|/32, |p11|/64,
# p2/32, (p3+8)/16, (p7+32)/64, (p11+64)/128.
K4=sp.zeros(10,7); b4=sp.zeros(10,1)
K4[0,0]=2
for slot,col in [(1,1),(2,3),(3,4),(4,5),(5,6),(6,2)]:
    K4[slot,col]=1
for slot,col in [(7,3),(8,5),(9,6)]:
    K4[slot,col]=R(1,2); b4[slot]=R(1,2)
A4=K4/eps

# Verify the exact layer-3 simplification in independent formal coordinates.
p0,p1,p2,p3,p4,p7,p11=sp.symbols("p0 p1 p2 p3 p4 p7 p11")
a1,a3,a4,a7,a11,B,r6,r10=sp.symbols("a1 a3 a4 a7 a11 B r6 r10")
h2=sp.Matrix([p0,(p1+a1)/2,p2,(p3+a3)/2,(p4+a4)/2,
              (-p1+a1)/4,r6,(p7+a7)/2,(-p4+a4)/2,
              2*(-p3+a3),r10,(p11+a11)/2,(-p7+a7)/2])
e0=8*p3+(a11+p11)/2-10
e1=B+a7/2-(a11+p11)/4+R(5,2)
e2=4*p3+4*a4+(a11+p11)/2-9
e3=-8*p2+16*a3-4*p7+100
e4=16*p2+2*p7-(a11+p11)/2-218
e6=B-2*a1+2*a4+81
expressions=sp.Matrix([e0,e1,e2,e3,e4,-e4,e6,-e2/2,-e1,-e3/8])
check=expressions.subs(B,p0/4+2*r6-r10)-(W3*h2+sb3)
assert all(sp.expand(z)==0 for z in check)

u=sp.Matrix(sp.symbols("u0:10"))
sub={B:1+6*u[0],a1:16*u[1],a3:8*u[2],a4:8*u[3],
     a7:32*u[4],a11:64*u[5],p2:32*u[6],p3:16*u[7]-8,
     p7:64*u[8]-32,p11:128*u[9]-64}
ex=expressions.subs(sub).applyfunc(sp.expand)
P3=ex.jacobian(u); q3=(ex-P3*u).applyfunc(sp.simplify)
assert not any(z.free_symbols for z in q3)

# Verify the head after opposite-pair cancellation and stability of source unit 6.
z0,z1,z2,z3,z4,z6=sp.symbols("z0 z1 z2 z3 z4 z6")
w0,w1,w2,w3,w4=sp.symbols("w0 w1 w2 w3 w4") # absolute values
h3=sp.Matrix([(z0+w0)/2,(z1+w1)/2,(z2+w2)/2,(z3+w3)/2,
              (z4+w4)/2,(-z4+w4)/2,z6,(-z2+w2)/4,
              (-z1+w1)/2,(-z3+w3)/16])
desired=sp.Matrix([-w0/4-w2-w3/2-z0/4-z3/4+2*z6+sc[0],
                    w0/4+2*w1+w2-w4/4+z0/4+sc[1]])
assert all(sp.expand(z)==0 for z in SV*h3+sc-desired)

# Five absolute values plus two safely positive affine carriers.
A5=sp.Matrix.vstack(P3[:5,:],-P3[0,:]/4-P3[3,:]/4+2*P3[6,:],P3[0,:]/4)
b5=sp.Matrix(list(q3[:5])+[-q3[0]/4-q3[3]/4+2*q3[6]+sc[0],q3[0]/4+sc[1]])
shifts=[]
for i in [5,6]:
    cube_min=b5[i]+sum(min(R(0),A5[i,j]) for j in range(10))
    shift=max(R(0),1-cube_min)
    shifts.append(shift); b5[i]+=shift
V=sp.Matrix([[-R(1,4),0,-1,-R(1,2),0,1,0],
             [R(1,4),2,1,0,-R(1,4),0,1]])
c=-sp.Matrix(shifts)

mats=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c)
out={name: np.array(mat,dtype=np.float64).reshape((-1,) if name.startswith("b") or name=="c" else mat.shape)
     for name,mat in mats.items()}
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=1e15 for a in out.values())
np.savez("/work/answer.npz",**out)
np.savez("/work/design_algebra.npz",U=np.array(U,float),v=np.array(v,float).ravel(),
         Q=np.array(Q,float),qb=np.array(qb,float).ravel(),
         P3=np.array(P3,float),q3=np.array(q3,float).ravel(),
         K4=np.array(K4,float),eps=np.array(float(eps)))
print("All symbolic identity checks passed.")
print("Snake epsilon:",float(eps))
print("Maximum submitted weight:",max(np.max(np.abs(a)) for a in out.values()))
print("Affine-carrier shifts:",shifts)
gain=np.max(np.sum(np.abs(out["V"])@np.abs(out["A5"]),axis=1))
snake_only_bound=gain*2*float(eps)*(2+2*float(eps)+float(eps)**2)
print("Final-stage infinity-norm gain:",gain)
print("Uniform exact-arithmetic Snake-error bound:",snake_only_bound)
print("Wrote /work/answer.npz")

# WHY: Derive exact feature identities from the weights and certify fixed activations using box bounds.
import numpy as np
import sympy as sp
S = np.load("/work/supplied.npz")
M = lambda x: sp.Matrix(np.asarray(x).tolist())
x,y,z = sp.symbols("x y z")
aa,bb,cc,dd,ff,gg = sp.symbols("abs_a abs_b abs_c abs_d abs_f abs_g")
a=x+2*y+z-2
b=-x+z+sp.Rational(1,4)
c=-x+z+1
d=-x-y+sp.Rational(1,2)
f=x+2*y+sp.Rational(1,2)
g=f-4
e=2*x+z+3
features=[aa,bb,cc,dd,ff,gg,x,y,z]
h=sp.Matrix([
    2*(aa+a), 2*(bb+b), cc+c, (cc-c)/2, (aa-a)/2,
    2*(dd+d), (bb-b)/2, dd-d, e, (ff+f)/2, (gg+g)/2
])
W2=M(S["src_W2"]).applyfunc(sp.Rational)
b2=M(S["src_b2"]).applyfunc(sp.Rational)
SV=M(S["src_V"]).applyfunc(sp.Rational)
sc=M(S["src_c"]).applyfunc(sp.Rational)
r=(W2*h+b2).applyfunc(sp.expand)
print("Exact second-layer preactivations in absolute-value features:")
for i,expr in enumerate(r):
    print(i, ":", expr)

def row(expr):
    return [sp.expand(expr).coeff(v) for v in features]+[
        sp.expand(expr).subs({v:0 for v in features})]
B=sp.Matrix([row(expr) for expr in r])
T=sp.Matrix([row(r[i]/s) for i,s in [(0,1),(1,1),(2,1),(3,1),(4,4),(5,1),(6,2)]])
pairs={0:(0,1),1:(1,1),2:(2,1),3:(3,1),4:(4,4),5:(5,1),
       6:(6,2),7:(4,-4),11:(5,-1),12:(3,-8),13:(2,-4)}
C=sp.zeros(2,7)
R=sp.zeros(2,10)
R[:,-1]=sc
for j in [9,10]:
    R += SV[:,j]*B[j,:]
for j,(i,s) in pairs.items():
    assert B[j,:] == s*T[i,:]
    C[:,i] += abs(s)*SV[:,j]/2
    R += s*SV[:,j]*T[i,:]/2
print("Coefficients of the seven second-stage absolute values:\n",C)
print("Remaining affine feature expressions:")
F=sp.Matrix(features+[1])
print(R*F)

lo=S["box_lo"]; hi=S["box_hi"]
def affine_bounds(expr):
    co=np.array([float(sp.expand(expr).coeff(v)) for v in (x,y,z)])
    bias=float(expr.subs({x:0,y:0,z:0}))
    return (bias+np.minimum(co*lo,co*hi).sum(),
            bias+np.maximum(co*lo,co*hi).sum())
bounds={name:affine_bounds(expr) for name,expr in
        [("a",a),("b",b),("c",c),("d",d),("f",f),("g",g),("e",e)]}
print("Affine box bounds:",bounds)
amax=max(map(abs,bounds["a"])); bmax=max(map(abs,bounds["b"]))
print("r8 upper bound:", .5*bounds["a"][1]+bmax-7)
print("r9 lower bound:", -bounds["a"][1]+7)
print("r10 lower bound:", 2*bounds["a"][0]-4*bounds["b"][1]+21)
assert bounds["e"][0]>0
assert .5*bounds["a"][1]+bmax-7<0
assert -bounds["a"][1]+7>0
assert 2*bounds["a"][0]-4*bounds["b"][1]+21>0
np.savez("/work/reduction.npz", T=np.array(T,dtype=np.float64),
         C=np.array(C,dtype=np.float64), R=np.array(R,dtype=np.float64),
         B=np.array(B,dtype=np.float64))

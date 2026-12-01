# WHY: Construct target weights from exact algebraic identities, certify domain bounds,
# and bound the small-angle approximation without evaluating either network.
import numpy as np
import sympy as s
D=np.load("/work/source_weights.npz")
R1=np.load("/work/reduced1.npz"); R2=np.load("/work/reduced2.npz")
Q=lambda a:s.Matrix(a).applyfunc(lambda v:s.Rational(float(v)))
# Verify the triangle identity separately on each affine segment.
t=s.symbols("t", real=True)
pieces=[
    (-2*(s.Rational(5,2)-t)+2*(s.Rational(17,4)-t)+2*t,
     (4*t-3)/7),
    (-2*(t-s.Rational(5,2))+2*(s.Rational(17,4)-t)+2*t,
     (17-4*t)/7),
    (-2*(t-s.Rational(5,2))+2*(t-s.Rational(17,4))+2*t,
     (4*t-17)/7)]
for lhs,tau in pieces:
    assert s.expand(lhs-5-s.Rational(7,2)*tau)==0

def interval(M,b,lo,hi):
    return (np.maximum(M,0)@lo+np.minimum(M,0)@hi+b,
            np.maximum(M,0)@hi+np.minimum(M,0)@lo+b)
wl,wh=R2["wl"],R2["wh"]
rlo,rhi=interval(R2["R2"],R2["d2"].ravel(),wl,wh)
rmax=np.maximum(abs(rlo),abs(rhi))
# Conservative bounds on every third-layer source preactivation.
H,F,e=R2["H3"],R2["F3"],R2["e3"].ravel()
hlo,hhi=interval(H,np.zeros(5),np.zeros(7),rmax)
flo,fhi=interval(F,e,wl,wh)
zlo,zhi=hlo+flo,hhi+fhi
print("third-layer preactivation bounds:", list(zip(zlo,zhi)))
assert zlo[0]>0 and zhi[2]<0
assert np.array_equal(H[4],-H[1])
assert np.array_equal(F[4],-F[1]) and e[4]==-e[1]
margin=819-6*zhi[0]+2*zlo[3]
print("head output 2: inactive third-logit dominance margin >=",margin)
assert margin>0

# Sine 1 represents a slightly contracted input, still inside the input box.
eps1=2.0**-32
eps4=2.0**-36
mid=(D["box_lo"]+D["box_hi"])/2
P,d=R1["P"],R1["d"].ravel()
lin,offset=R2["lin"],R2["offset"].ravel()
shift=np.array([0.,0.,0.,0.,0.,2.,6.,0.])
input_map=np.vstack([P,lin])
input_bias=np.r_[d,offset]+shift
A1=eps1*np.eye(5)
b1=-eps1*mid
A2=input_map/eps1
b2=input_map@mid+input_bias

# Triangle channels 0..4 represent five scaled absolute values.
A3=np.zeros((9,8)); b3=np.zeros(9)
A3[:5]=R2["R2"][:5]/32
b3[:5]=(R2["d2"].ravel()[:5]-R2["R2"][:5]@shift)/32
# Channel 5 is the folded combination of two other absolute values.
A3[5,7]=4/7
b3[5]=-17/7
# Three positive, nonfolding channels carry the remaining affine forms.
L=np.vstack([F[0].copy(),F[1],F[3]])
L[0,7]-=2
carry_shift=np.array([40.,4.,40.])
carry_scale=np.array([64.,16.,64.])
A3[6:]=L/carry_scale[:,None]
b3[6:]=(carry_shift-L@shift)/carry_scale
clo,chi=interval(L,carry_shift,wl,wh)
print("ordinary triangle argument ranges:",list(zip(rlo[:5]/32,rhi[:5]/32)))
print("affine triangle argument ranges:",list(zip(clo/carry_scale,chi/carry_scale)))
assert np.max(rmax[:5]/32)<1
assert np.all(clo>0) and np.all(chi<carry_scale)

# Reconstruct (a,s,v): source third preactivations 0,1,3.
T=np.zeros((3,9))
T[0,4]=-32; T[0,5]=3.5; T[0,6]=64
T[1,0]=-32; T[1,1]=-32; T[1,2]=32; T[1,7]=16
T[2,1]=128; T[2,3]=64; T[2,8]=64
latent_bias=np.array([49.25,-4.25,-41.5])
latent_center=np.array([64.,0.,0.])
A4=eps4*T
b4=eps4*(latent_bias-latent_center)

# Zero-sum logits: output 1 is max(4s+50,-8s+50);
# output 2 is max(-2a+2v+273,-2a+273).
J=np.array([[0,4,0],[0,-8,0],[0,4,0],
            [-2,0,2],[-2,0,0],[4,0,-2]],dtype=float)
head_bias=np.array([50.,50.,-100.,273.,273.,-546.])
V=J/eps4
c=head_bias+J@latent_center
assert np.array_equal(V[:3].sum(axis=0),np.zeros(3))
assert np.array_equal(V[3:].sum(axis=0),np.zeros(3))
assert c[:3].sum()==0 and c[3:].sum()==0
answer=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,V=V,c=c)
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(abs(a))<=1e15
           for a in answer.values())
np.savez("/work/answer.npz",**answer)

# Uniform real-arithmetic approximation bounds using |sin(u)-u| <= |u|^3/6.
radius=(D["box_hi"]-D["box_lo"])/2
input_error=eps1**2*radius**3/6
source_lipschitz=abs(D["src_V"])@abs(D["src_W3"])@abs(D["src_W2"])@abs(D["src_W1"])
first_error=source_lipschitz@input_error
latent_max=np.maximum(abs(zlo[[0,1,3]]-latent_center),
                      abs(zhi[[0,1,3]]-latent_center))
last_error=eps4**2*latent_max**3/6
head_error=np.array([8*last_error[1],2*last_error[0]+2*last_error[2]])
print("uniform small-angle error bound, excluding floating-point roundoff:",
      first_error+head_error)
print("largest submitted magnitude:",max(np.max(abs(a)) for a in answer.values()))
np.savez("/work/design_bounds.npz",zlo=zlo,zhi=zhi,input_error=input_error,
         first_error=first_error,head_error=head_error,head_margin=margin)
print("Wrote /work/answer.npz")

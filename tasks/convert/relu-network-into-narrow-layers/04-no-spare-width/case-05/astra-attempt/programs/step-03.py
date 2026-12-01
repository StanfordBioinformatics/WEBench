# WHY: Construct target weights from the verified algebraic design and bound approximation
# and roundoff errors over the entire box, without evaluating a network at any point.
import numpy as np
import itertools
S=np.load("/work/source_weights.npz")
D=np.load("/work/reduction.npz")
B,d,Q,qb=[D[k] for k in ["B","d","Q","qb"]]
qlo,qhi,wlo,whi=[D[k] for k in ["qlo","qhi","wlo","whi"]]
s=eta=2.0**-48
A1=s*np.eye(5); b1=np.zeros(5)
A2=Q/s; b2=qb.copy()
A3=eta*B; b3=eta*d

# Six absolute values, then five affine carriers kept strictly positive.
P=np.zeros((11,8))
P[:6,:6]=np.eye(6)
for row,col in [(6,0),(7,1),(8,3),(9,6),(10,7)]:
    P[row,col]=1
A4=P/eta
b4=np.array([0,0,0,0,0,0,64,32,16,0,0.],dtype=np.float64)

# Affine expressions for p0,p1,p3,p4,p6 from the eleven layer-4 channels.
F=np.zeros((5,11))
F[0,[1,7,9,4]]=[1,1,-.5,-.25]
F[1,[2,3,8,5]]=[-.5,2,2,.5]
F[2,[0,6,10]]=[-1,-.5,2]
F[3,[6,5]]=[.5,-.5]
F[4,[1,7,3,8]]=[-1,-1,1,1]
f=np.array([7.5,70.5,-10.5,-26,15.])
ix=[0,2,3,4,0,1,2]
A5=F[ix].copy()
b5=f[ix]+np.array([0,0,0,0,128,0,128.])
V=np.array([
    [2,0,-2,0,0,-2,0],
    [0,1,1,0,0,1,1],
    [1,-.5,-2,0,0,0,-.5],
    [0,1,0,-1,-1,0,1]],dtype=np.float64)
c=np.array([3,-129,65,-2.],dtype=np.float64)
weights={k:np.asarray(v,dtype=np.float64) for k,v in
    dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,A4=A4,b4=b4,
         A5=A5,b5=b5,V=V,c=c).items()}
assert all(np.all(np.isfinite(a)) and np.max(abs(a))<=1e15 for a in weights.values())
np.savez("/work/answer.npz",**weights)

def aff_bounds(M,b,l,h):
    Mp,Mn=np.maximum(M,0),np.minimum(M,0)
    return Mp@l+Mn@h+b, Mp@h+Mn@l+b
def abs_bounds(l,h):
    return np.where((l<=0)&(h>=0),0,np.minimum(abs(l),abs(h))),np.maximum(abs(l),abs(h))
z4lo,z4hi=aff_bounds(P,b4,wlo,whi)
g4lo,g4hi=abs_bounds(z4lo,z4hi)
assert np.all(z4lo[6:]>0)
plo,phi=aff_bounds(F,f,g4lo,g4hi)
z5lo,z5hi=aff_bounds(A5,b5,g4lo,g4hi)
g5lo,g5hi=abs_bounds(z5lo,z5hi)
assert np.all(z5lo[4:]>0)
print("Layer-4 affine-carrier lower bounds:",z4lo[6:])
print("Reduced p bounds [p0,p1,p3,p4,p6]:",np.column_stack([plo,phi]))
print("Layer-5 affine-carrier lower bounds:",z5lo[4:])
print("Largest submitted weight:",max(np.max(abs(a)) for a in weights.values()))

# Real-arithmetic approximation bound, including a coefficient-representation allowance.
mx=np.maximum(abs(S["box_lo"]),abs(S["box_hi"]))
u=np.finfo(float).eps/2
wm=np.maximum(abs(wlo),abs(whi))
ex=s*mx**2
eq=abs(Q)@ex+u*(abs(Q)@mx+abs(qb))
ew_pre=abs(B)@eq
ew=ew_pre+eta*(wm+ew_pre)**2
real_error=abs(V)@(abs(A5)@(abs(P)@ew))
print("Analytic approximation-error bounds by output:",real_error)

# Conservative floating-point error propagation. rho exceeds the standard gamma_n
# for every dot product here and leaves slack for the elementary activation operations.
rho=64*np.finfo(float).eps
ez1=rho*s*mx
zm=s*mx+ez1
ex=(ez1+zm**2*(1+rho)**3+rho*(zm+zm**2))/s
qlinlo,qlinhi=aff_bounds(Q,qb,S["box_lo"],S["box_hi"])
qm_pre=np.maximum(abs(qlinlo),abs(qlinhi))
eq_pre=abs(Q)@ex+rho*(abs(Q)@(mx+ex)+abs(qb))
eq_pre+=u*(abs(Q)@mx+abs(qb))
eq=eq_pre+rho*(1+qm_pre+eq_pre)
qm=np.maximum(abs(qlo),abs(qhi))
ew_pre=abs(B)@eq+rho*(abs(B)@(qm+eq)+abs(d))
ew=ew_pre+eta*(wm+ew_pre)**2+rho*(wm+ew_pre)
eg4=abs(P)@ew+rho*(abs(P)@(wm+ew)+abs(b4))
eg5=abs(A5)@eg4+rho*(abs(A5)@(g4hi+eg4)+abs(b5))
etarget=abs(V)@eg5+rho*(abs(V)@(g5hi+eg5)+abs(c))

# Independent interval/roundoff bound for the original source computation.
hl,hh=S["box_lo"].copy(),S["box_hi"].copy()
e=np.zeros(5)
for j in range(1,4):
    M,b=S[f"src_W{j}"],S[f"src_b{j}"]
    zl,zh=aff_bounds(M,b,hl,hh)
    hm=np.maximum(abs(hl),abs(hh))
    e=abs(M)@e+rho*(abs(M)@(hm+e)+abs(b))
    hl,hh=np.maximum(zl,0),np.maximum(zh,0)
M,b=S["src_V"],S["src_c"]
esource=abs(M)@e+rho*(abs(M)@(np.maximum(abs(hl),abs(hh))+e)+abs(b))
budget=10*(etarget+esource)
assert np.all(budget<1e-5)
print("10x-padded approximation/roundoff budgets:",budget)

# Prepare domain-only test inputs. This generates points but runs no networks.
corners=np.array(list(itertools.product(*zip(S["box_lo"],S["box_hi"]))),dtype=float)
np.save("/work/corners.npy",corners)
rng=np.random.default_rng(104)
interior=S["box_lo"]+(S["box_hi"]-S["box_lo"])*rng.random((8,5))
interior[0]=(S["box_lo"]+S["box_hi"])/2
np.save("/work/interior.npy",interior)
np.savez("/work/design_bounds.npz",real_error=real_error,padded_budget=budget,
         p_lower=plo,p_upper=phi)
print("Wrote /work/answer.npz and non-behavioral test inputs.")

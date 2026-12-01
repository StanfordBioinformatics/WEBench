# WHY: Derive an algebraic reduction and domain bounds from the weights only.
import numpy as np
s = np.load("/work/source_arrays.npz")
W1,b1,W2,b2,V,c = [s[k] for k in
    ["src_W1","src_b1","src_W2","src_b2","src_V","src_c"]]
lo,hi = s["box_lo"],s["box_hi"]
def affine_bounds(M,b,lo,hi):
    return (np.maximum(M,0)@lo+np.minimum(M,0)@hi+b,
            np.maximum(M,0)@hi+np.minimum(M,0)@lo+b)
tl,th = affine_bounds(W1,b1,lo,hi)
positive = np.flatnonzero(tl >= 0)
negative = np.flatnonzero(th <= 0)
mixed = np.flatnonzero((tl < 0)&(th > 0))
print("First preactivation domain bounds:",np.c_[tl,th])
print("Always positive:",positive,"always negative:",negative)

aug = np.c_[W1,b1]
reps, assignments = [], {}
for i in mixed:
    for j,r in enumerate(reps):
        pivot = np.flatnonzero(aug[r])[0]
        ratio = aug[i,pivot]/aug[r,pivot]
        if np.array_equal(aug[i],ratio*aug[r]):
            assignments[i]=(j,ratio)
            break
    else:
        assignments[i]=(len(reps),1.)
        reps.append(i)
m=len(reps)
Rabs=np.zeros((14,m)); Rlin=np.zeros((14,3)); Rconst=np.zeros(14)
for i in positive:
    Rlin[i]=W1[i]; Rconst[i]=b1[i]
for i in mixed:
    j,ratio=assignments[i]
    Rabs[i,j]=abs(ratio)/2
    Rlin[i]=W1[i]/2; Rconst[i]=b1[i]/2
Ca=W2@Rabs; Cl=W2@Rlin; Cb=W2@Rconst+b2
print("Absolute-value representatives:",reps)
print("Second-layer absolute coefficients:\n",Ca)
print("Second-layer linear coefficients:\n",Cl)
print("Second-layer constants:",Cb)
for i,j,r in [(2,1,-1.),(4,3,-2.),(6,5,-.5)]:
    assert np.array_equal(Ca[i],r*Ca[j])
    assert np.array_equal(Cl[i],r*Cl[j])
    assert Cb[i]==r*Cb[j]
# q0 >= 41 - 4*max(t2) = 1; all its other contributions are nonnegative.
assert np.array_equal(np.flatnonzero(W2[0]),np.array([2,3,5,11]))
assert W2[0,2] == -4 and np.all(W2[0,[3,5,11]] >= 0)
p_lower = b2[0]+W2[0,2]*th[2]
assert p_lower > 0
print("Certified q0 lower bound:",p_lower)

rlo,rhi=tl[reps],th[reps]
absmax=np.maximum(abs(rlo),abs(rhi))
al,ah=affine_bounds(Ca,Cb,np.zeros(m),absmax)
ll,lh=affine_bounds(Cl,np.zeros(7),lo,hi)
ql,qh=al+ll,ah+lh
print("Second preactivation conservative bounds:\n",np.c_[ql,qh])
M=2.**np.ceil(np.log2(max(abs(ql[1]),abs(qh[1]))+1))
print("Positive q1 carrier shift:",M)

# Verify the output formula algebraically, using ReLU(v)=(|v|+v)/2.
# Feature order: |q1|, |q3|, |q5|, q0, q1.
H=np.array([[-4.,1.,0.,0.,2.],
            [4.,0.,-1.,.5,0.],
            [0.,1.,0.,-1.,4.]])
Hderived=np.zeros((3,5))
Hderived[:,3]=V[:,0]
for pos,neg,scale,feature in [(1,2,1.,0),(3,4,2.,1),(5,6,.5,2)]:
    Hderived[:,feature]=(V[:,pos]+scale*V[:,neg])/2
    signed=(V[:,pos]-scale*V[:,neg])/2
    if pos==1:
        Hderived[:,4]=signed
    else:
        assert np.array_equal(signed,np.zeros(3))
assert np.array_equal(H,Hderived)

# Bounds for the source's sensitivity to input perturbations.
L=np.abs(V)@np.abs(W2)@np.abs(W1)
ylo,yhi=affine_bounds(V,c,np.maximum(ql,0),np.maximum(qh,0))
print("Per-output l_inf Lipschitz upper bounds:",L.sum(axis=1))
print("Conservative source-output bounds:",np.c_[ylo,yhi])
np.savez("/work/reduction.npz", reps=np.array(reps),Ca=Ca,Cl=Cl,Cb=Cb,
         H=H,M=M,ql=ql,qh=qh,tl=tl,th=th)

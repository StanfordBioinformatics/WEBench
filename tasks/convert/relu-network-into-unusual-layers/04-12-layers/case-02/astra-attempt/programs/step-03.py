# WHY: Construct weights from algebraic identities and box bounds, without evaluating a network.
import numpy as np
from itertools import product
from scipy.optimize import linprog

w = np.load("/work/source_weights.npz")
W1,b1,W2,b2,SV,sc = [w[n] for n in
    ["src_W1","src_b1","src_W2","src_b2","src_V","src_c"]]
lo,hi = w["box_lo"],w["box_hi"]

def affine_bounds(M,b,l,h):
    return (np.maximum(M,0)@l + np.minimum(M,0)@h + b,
            np.maximum(M,0)@h + np.minimum(M,0)@l + b)

pl,pu = affine_bounds(W1,b1,lo,hi)
hl,hu = np.maximum(pl,0),np.maximum(pu,0)
ql,qu = affine_bounds(W2,b2,hl,hu)
active = np.flatnonzero(pl > 0)
other = np.array([i for i in range(16) if i not in active])
assert np.array_equal(active,[1,2])
assert len(other)==14
assert np.array_equal(W2[2],-2*W2[0]) and b2[2]==-2*b2[0]
assert np.array_equal(W2[4],-W2[3]) and b2[4]==-b2[3]
assert np.array_equal(SV,[[0,-2,0,5,1,0],[0,0,0,0,0,.25],[2,1,1,0,0,0]])
assert np.array_equal(sc,[266,32,1])

# Check identities used to bound t = second preactivation 1.
for i,j,f in [(0,11,-8),(3,15,-2),(5,10,-1),(6,8,-.5),(12,13,-1)]:
    assert np.array_equal(W1[j],f*W1[i]) and b1[j]==f*b1[i]
trow = np.zeros(16)
trow[[0,11,6,8,12,13]] = [-2,-.25,-3,-2,-.5,.5]
assert np.array_equal(trow,W2[1])
# t = 42.5 - 2|p0| - 2|p6| - p6 - p12/2.
tlo = b2[1] - 2*max(abs(pl[0]),abs(pu[0])) \
      - max(-pl[6],3*pu[6],0) - .5*pu[12]
thi = b2[1] - .5*pl[12]
assert tlo>0
# Certify that the extra third head branch cannot dominate.
y0_branch_lower = sc[0] - qu[3] - 2*thi
y0_extra_upper = -2*sc[0] - 4*ql[3] + 4*thi
y1_extra_upper = -.25*ql[5] - 2*sc[1]
assert y0_extra_upper < y0_branch_lower
assert y1_extra_upper < sc[1]

eps = 2.0**-44
triangle_scale = 2.0**-7
carry_scale = 2.0**-4
a = {}
shapes = [(10,5),(10,10),(20,10),(10,10),(10,10),(10,10),
          (20,10),(16,20),(8,8),(8,8),(8,8)]
for k,shape in enumerate(shapes,1):
    a[f"A{k}"]=np.zeros(shape,dtype=np.float64)
    a[f"b{k}"]=np.zeros(shape[0],dtype=np.float64)

# Layers 1--6 carry eps*x in the first five channels.
a["A1"][:5]=eps*np.eye(5)
a["A2"]=np.eye(10)
a["A3"][:10]=np.eye(10)
a["b3"][10:]=1.
for k in [4,5,6]:
    a[f"A{k}"]=np.eye(10)

# Triangle is |z| on [-1,1]; the shifted carry channels are positive.
a["A7"][:14,:5]=(triangle_scale/eps)*W1[other]
a["b7"][:14]=triangle_scale*b1[other]
a["A7"][14:19,:5]=(carry_scale/eps)*np.eye(5)
a["b7"][14:19]=4*carry_scale
assert np.max(np.maximum(abs(pl[other]),abs(pu[other])))*triangle_scale < 1
assert np.min((lo+4)*carry_scale)>0
assert np.max((hi+4)*carry_scale)<1

# h_i = d_i*p_i + |p_i|/2 for non-always-positive units;
# h_i = p_i for the two always-positive units.
d=np.full(16,.5)
d[active]=1
F=(W2*d[None,:])@W1
offset=W2@(d*b1)+b2
selected=np.array([0,1,3,5])  # r,t,s,v
a["A8"][:4,:14]=eps*(.5/triangle_scale)*W2[selected][:,other]
a["A8"][:4,14:19]=eps/carry_scale*F[selected]
a["b8"][:4]=eps*(offset[selected]-4*np.sum(F[selected],axis=1))
a["b8"][8:]=1.
for k in [9,10,11]:
    a[f"A{k}"]=np.eye(8)

# Three zero-sum affine branches per output.
C=np.zeros((9,8))
C[0,:4]=[0,-2,5,0]
C[1,:4]=[0,-2,-1,0]
C[2,:4]=[0,4,-4,0]
C[3,3]=.25
C[5,3]=-.25
C[6,:4]=[2,1,0,0]
C[7,:4]=[-2,1,0,0]
C[8,:4]=[0,-2,0,0]
a["V"]=C/eps
a["c"]=np.array([266,266,-532,32,32,-64,1,1,-2],dtype=np.float64)
assert np.all(C.reshape(3,3,8).sum(axis=1)==0)
assert np.all(a["c"].reshape(3,3).sum(axis=1)==0)
assert all(v.dtype==np.float64 and np.isfinite(v).all() and
           np.max(np.abs(v))<=1e15 for v in a.values())
np.savez("/work/answer.npz",**a)

# Analytic approximation bounds, not evaluations at input points.
B=eps*max(np.max(abs(lo)),np.max(abs(hi)))
err=0.
for kind in ["snake","softsign","sine","snake","snake"]:
    if kind=="snake":
        err+=B*B
        B+=B*B
    elif kind=="softsign":
        err+=B*B
    else:
        err+=B**3/6
xerr=err/eps
L=np.abs(W2)@np.abs(W1)@np.ones(5)
preerr=L[selected]*xerr
Z=np.maximum(abs(ql[selected]),abs(qu[selected]))+preerr
tailerr=eps*Z**2+eps**2*Z**3/3
headerr=np.max((np.abs(C[:,:4])@(preerr+tailerr)).reshape(3,3),axis=1)
print("First preactivation intervals:",np.column_stack([pl,pu]))
print("Second preactivation interval bounds:",np.column_stack([ql,qu]))
print("Certified t interval:",tlo,thi)
print("Head extra-branch bounds:",y0_extra_upper,y0_branch_lower,y1_extra_upper)
print("Normalized input approximation bound:",xerr)
print("Real-arithmetic output error bounds:",headerr)
print("Largest submitted weight:",max(np.max(abs(v)) for v in a.values()))

# Predetermined diagnostic inputs: corners, center, face centers,
# and LP witnesses for first-layer hyperplanes. No network is run here.
corners=np.array(list(product(*zip(lo,hi))),dtype=np.float64)
center=(lo+hi)/2
faces=[]
for i in range(5):
    for side in [lo[i],hi[i]]:
        x=center.copy()
        x[i]=side
        faces.append(x)
witnesses=[]
for i in other:
    result=linprog(np.zeros(5),A_eq=W1[i:i+1],b_eq=-b1[i:i+1],
                   bounds=list(zip(lo,hi)),method="highs")
    if result.success:
        witnesses.append(result.x)
points=np.vstack([corners,center,np.array(faces),np.array(witnesses)])
np.save("/work/diagnostic_points.npy",points)
print("Diagnostic point count:",len(points))
for start in range(0,len(points),8):
    filename=f"/work/probe_{start//8}.npy"
    np.save(filename,points[start:start+8])
    print(filename,len(points[start:start+8]))

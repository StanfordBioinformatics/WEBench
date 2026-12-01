# WHY: Bound conversion error from weights and intervals, summarize EXECUTE output,
# and obtain test inputs as LP witnesses of source hyperplanes; no network is run here.
import numpy as np
from scipy.optimize import linprog
S = np.load("/work/source_arrays.npz")
T = np.load("/work/answer.npz")
C = np.load("/work/construction.npz")
u = 2.0**-53
def gamma(n):
    return n*u/(1-n*u)
def interval(M,b,l,h):
    P,N = np.maximum(M,0),np.minimum(M,0)
    return P@l+N@h+b, P@h+N@l+b
lo,hi = S["box_lo"],S["box_hi"]
xmag = np.maximum(np.abs(lo),np.abs(hi))
W1,b1,W2,b2,Vs,cs = (S[k] for k in
    ["src_W1","src_b1","src_W2","src_b2","src_V","src_c"])
l1,h1 = interval(W1,b1,lo,hi)
h1mag = np.maximum(h1,0)
s1err = gamma(4)*(np.abs(W1)@xmag+np.abs(b1))
l2,h2 = interval(W2,b2,np.maximum(l1,0),h1mag)
h2mag = np.maximum(h2,0)
s2err = np.abs(W2)@s1err + gamma(15)*(np.abs(W2)@(h1mag+s1err)+np.abs(b2))
syerr = np.abs(Vs)@s2err + gamma(8)*(np.abs(Vs)@(h2mag+s2err)+np.abs(cs))

g1mag = C["g1hi"]
g1err = gamma(4)*(np.abs(T["A1"])@xmag+np.abs(T["b1"]))
g2lo,g2hi = interval(T["A2"],T["b2"],C["g1lo"],g1mag)
g2mag = np.maximum(np.abs(g2lo),np.abs(g2hi))
g2err = np.abs(T["A2"])@g1err + gamma(17)*(np.abs(T["A2"])@(g1mag+g1err)+np.abs(T["b2"]))
eps = float(C["eps"])
linear_err = (np.abs(T["A3"][:3])@g2err
    + gamma(11)*(np.abs(T["A3"][:3])@(g2mag+g2err)+np.abs(T["b3"][:3]))/eps

# Magnitude/error recurrence using |sin(t)|<=|t|,
# |sin(t)-t|<=|t|^3/6, plus a conservative allowance for elementary rounding.
ymag = np.maximum(np.abs(C["yl"]),np.abs(C["yu"]))
q = eps*(ymag+linear_err)
tailerr = np.zeros(3)
for typ in [3,4,3,3,4,4]:
    if typ == 3:
        delta = q*q + 8*u*(q+q*q)
    else:
        delta = q*q*q/6 + 8*u*q
    tailerr += delta/eps
    q += delta
total = syerr+linear_err+tailerr
print("Source float64 affine-error bound:",syerr)
print("Conversion affine-error bound:",linear_err)
print("Smooth-tail error bound:",tailerr)
print("Total analytical error estimates:",total)

P = np.load("/work/pass_1.npz")
print("Pass 1 saved keys:",P.files)
if "source__outputs" in P and "answer__outputs" in P:
    err = np.abs(P["source__outputs"]-P["answer__outputs"])
    print("Pass 1 maximum absolute error:",np.max(err))
    print("Pass 1 maximum normalized error:",
          np.max(err/np.maximum(1,np.abs(P["source__outputs"]))))

# Maximize box-interior margin subject to a first-layer affine form being zero.
rows = [0,1,3,4,5,6,8,12]
width = hi-lo
Aub = np.vstack((np.column_stack((-np.eye(3),width)),
                 np.column_stack(( np.eye(3),width))))
bub = np.concatenate((-lo,hi))
points = []
for i in rows:
    res = linprog([0,0,0,-1], A_ub=Aub,b_ub=bub,
                  A_eq=np.array([[*W1[i],0.0]]), b_eq=[-b1[i]],
                  bounds=[(None,None)]*3+[(0,None)],method="highs")
    assert res.success
    points.append(res.x[:3])
np.save("/work/kink_inputs.npy",np.asarray(points))
rng = np.random.default_rng(50321)
np.save("/work/interior_inputs.npy",rng.uniform(lo,hi,size=(8,3)))
print("Saved 8 LP hyperplane witnesses and 8 independent interior test inputs.")

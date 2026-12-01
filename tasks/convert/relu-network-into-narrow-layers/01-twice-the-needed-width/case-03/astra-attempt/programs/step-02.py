# WHY: Establish an exact weight factorization and whole-box interval bounds for the algebraic conversion.
import numpy as np
import sympy as sp
S = np.load("/work/source_arrays.npz")
W1,b1,W2,b2,W3,b3 = [S[k] for k in ["src_W1","src_b1","src_W2","src_b2","src_W3","src_b3"]]
def exact_matrix(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])
M = exact_matrix(W2)
basis = list(M.T.rref()[1])
R = M[basis, :]
cols = list(R.rref()[1])
T = M[:, cols] * R[:, cols].inv()
assert T*R == M
Rn,Tn = np.array(R,dtype=np.float64),np.array(T,dtype=np.float64)
assert np.array_equal(Tn@Rn,W2)
print("W2 rank:",len(basis),"; independent rows:",basis)
print("Exact reconstruction T:\n",Tn)

def affine_bounds(A,b,lo,hi):
    P,N=np.maximum(A,0),np.minimum(A,0)
    return P@lo+N@hi+b, P@hi+N@lo+b
lo,hi=S["box_lo"],S["box_hi"]
bounds={}
for j in range(1,4):
    l,u=affine_bounds(S[f"src_W{j}"],S[f"src_b{j}"],lo,hi)
    bounds[f"z{j}_lo"],bounds[f"z{j}_hi"]=l,u
    lo,hi=np.maximum(l,0),np.maximum(u,0)
    print(f"Layer {j} whole-box preactivation intervals:\n",np.column_stack((l,u)))
vl,vu=affine_bounds(Rn,np.zeros(len(basis)),
                    np.maximum(bounds["z1_lo"],0),np.maximum(bounds["z1_hi"],0))
print("Seven carried-coordinate intervals:\n",np.column_stack((vl,vu)))
bounds["v_lo"],bounds["v_hi"]=vl,vu
qlo,qhi=affine_bounds(.5*S["src_V"],np.zeros(2),bounds["z3_lo"],bounds["z3_hi"])
print("Final carried linear-term intervals:\n",np.column_stack((qlo,qhi)))
np.savez("/work/algebra.npz",R=Rn,T=Tn,basis=np.array(basis),q_lo=qlo,q_hi=qhi,**bounds)

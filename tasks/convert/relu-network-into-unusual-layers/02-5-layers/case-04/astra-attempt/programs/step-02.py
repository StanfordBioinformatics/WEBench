# WHY: Compute interval bounds over the whole box from weights, and verify algebraic identities.
# This is domain bounding, not evaluation at any input.
import numpy as np
D=np.load("/work/source_arrays.npz")
W1,b1,W2,b2,V,c=(D[k] for k in ["src_W1","src_b1","src_W2","src_b2","src_V","src_c"])
lo,hi=D["box_lo"],D["box_hi"]
def affine_bounds(A,b,l,u):
    return (np.maximum(A,0)@l + np.minimum(A,0)@u+b,
            np.maximum(A,0)@u + np.minimum(A,0)@l+b)
tlo,thi=affine_bounds(W1,b1,lo,hi)
hlo,hhi=np.maximum(tlo,0),np.maximum(thi,0)
slo,shi=affine_bounds(W2,b2,hlo,hhi)
print("First pre-activation intervals:\n",np.column_stack([tlo,thi]))
print("Second pre-activation interval bounds:\n",np.column_stack([slo,shi]))
print("Rows 4 and 1 are opposite:",np.array_equal(W2[4],-W2[1]) and b2[4]==-b2[1])
print("Rows 6 and 3 are opposite:",np.array_equal(W2[6],-W2[3]) and b2[6]==-b2[3])
# If s2,s5 are nonnegative: y_j = B_j + alpha_j relu(t_j),
# with t=(s0,s1,s3), alpha=(2,1,1).
B_W=np.stack([-2*W2[2],-.25*W2[1]-2*W2[2],2*W2[2]-.5*W2[5]])
B_b=np.array([79-2*b2[2],74-.25*b2[1]-2*b2[2],88+2*b2[2]-.5*b2[5]])
Blo,Bhi=affine_bounds(B_W,B_b,hlo,hhi)
print("Affine baseline interval bounds:\n",np.column_stack([Blo,Bhi]))
np.savez("/work/interval_bounds.npz",tlo=tlo,thi=thi,hlo=hlo,hhi=hhi,slo=slo,shi=shi,
         B_W=B_W,B_b=B_b,Blo=Blo,Bhi=Bhi)

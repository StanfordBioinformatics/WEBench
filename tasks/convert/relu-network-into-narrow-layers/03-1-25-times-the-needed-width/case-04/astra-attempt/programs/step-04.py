# WHY: Reduce the second-layer pairs algebraically and certify stable third-layer units using domain-wide bounds.
import numpy as np
S = np.load("/work/source_arrays.npz")
R = np.load("/work/reduction1.npz")
P,Q,r = R["P"],R["Q"],R["r"]
E = np.c_[P,Q]
chosen = np.array([1,2,3,4,8,12,14])
F, f = E[chosen], r[chosen]
J = np.zeros((15,7))
K = np.zeros((15,10))
k = np.zeros(15)
groups = [[(1,1),(11,-1)],[(2,1),(5,-.5)],[(3,1)],
          [(4,1),(10,-.125)],[(8,1)],[(12,1),(13,-.5)],[(14,1)]]
for j,group in enumerate(groups):
    for i,a in group:
        assert np.array_equal(E[i],a*F[j]) and r[i] == a*f[j]
        J[i,j] = abs(a)/2
        K[i] = a*F[j]/2
        k[i] = a*f[j]/2
for i in [0,7,9]:
    assert R["lower"][i] > 0
    K[i],k[i] = E[i],r[i]
assert R["upper"][6] < 0
W3,b3 = S["src_W3"],S["src_b3"]
G,T,t = W3@J,W3@K,W3@k+b3
l2,u2 = np.maximum(R["lower"],0),np.maximum(R["upper"],0)
l3 = np.maximum(W3,0)@l2+np.minimum(W3,0)@u2+b3
u3 = np.maximum(W3,0)@u2+np.minimum(W3,0)@l2+b3
np.set_printoptions(linewidth=220,suppress=True)
print("Third preacts in [abs(second_forms_7), abs(first_forms_5), x_5, constant]:")
print(np.c_[G,T,t])
print("Third-layer interval bounds:\n",np.c_[l3,u3])
assert l3[0] > 0 and u3[2] < 0
assert np.array_equal(G[1],-G[4]) and np.array_equal(T[1],-T[4]) and t[1] == -t[4]
# With a = third preact 0 and v = third preact 3, the head's extra
# channel 6*a - 2*v - 819 is strictly negative over the whole box.
extra_upper = 6*u3[0]-2*l3[3]-819
print("Upper bound on extra second-output head channel:",extra_upper)
assert extra_upper < 0
C,d = R["C"],R["d"]
lo,hi = S["box_lo"],S["box_hi"]
cl = np.maximum(C,0)@lo+np.minimum(C,0)@hi+d
cu = np.maximum(C,0)@hi+np.minimum(C,0)@lo+d
fl = np.r_[np.maximum(0,np.maximum(cl,-cu)),lo]
fu = np.r_[np.maximum(np.abs(cl),np.abs(cu)),hi]
keep = np.array([1,0,3])
carrier_lo = np.maximum(T[keep],0)@fl+np.minimum(T[keep],0)@fu
carrier_hi = np.maximum(T[keep],0)@fu+np.minimum(T[keep],0)@fl
print("Retained rows [t,a,v]:",keep)
print("Bounds on their affine carrier parts:\n",np.c_[carrier_lo,carrier_hi])
print("Carrier rank:",np.linalg.matrix_rank(T[keep]))
np.savez("/work/reduction2.npz",F=F,f=f,J=J,K=K,k=k,G=G,T=T,t=t,
         chosen=chosen,l3=l3,u3=u3,keep=keep,
         feature_lo=fl,feature_hi=fu,carrier_lo=carrier_lo,carrier_hi=carrier_hi)

# WHY: Construct an exact global upper-bound certificate and its attaining witness from the reduced weight equations.
import numpy as np
import sympy as sp
import pickle

with open("/work/reduced.pkl","rb") as f:
    R = pickle.load(f)
A,b,a,c,q,g,r = [R[k] for k in ["A","b","a","c","q","gain","radius"]]

# For z=A*x+b and A.T*lambda=a:
# a.T*x-g*sum(q_i*abs(z_i)) <= -lambda.T*b whenever |lambda_i|<=g*q_i.
lam = A.T.inv()*a
assert all(abs(lam[i]) <= g*q[i] for i in range(12))
xstar = -A.inv()*b
assert all(-1 <= v <= 1 for v in xstar)
assert A*xstar+b == sp.zeros(12,1)
M = c+g*r-(lam.T*b)[0]
assert M > R["M_linear"]
assert abs(float(M)-R["lp_max"]) < 1e-10

print("Exact maximiser:", list(xstar))
print("Exact maximum:", M)
print("Decimal maximum:", float(M))
print("Smallest dual-certificate margin:", float(min(g*q[i]-abs(lam[i]) for i in range(12))))
print("Exact global certificate verified.")

x = np.array(xstar,dtype=np.float64).ravel()
np.savez("/work/answer.npz", maximiser=x, maximum=np.array([float(M)],dtype=np.float64))
np.save("/work/witness.npy",x.reshape(1,12))
with open("/work/certificate.txt","w") as f:
    f.write("Exact global identity and dual certificate\n")
    f.write("maximiser = "+str(list(xstar))+"\nmaximum = "+str(M)+"\n")
    f.write("lambda = "+str(list(lam))+"\n")
    f.write("A^T lambda = a; |lambda_i| <= gain*q_i; A*xstar+b = 0; xstar in box.\n")
    f.write("Affine branch maximum = "+str(R["M_linear"])+"\n")

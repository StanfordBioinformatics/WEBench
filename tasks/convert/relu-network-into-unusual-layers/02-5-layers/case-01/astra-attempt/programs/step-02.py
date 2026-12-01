# WHY: Construct weights by algebraic ReLU identities and compute box-wide
# interval/error bounds. No network is evaluated at an input.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1, b1 = S["src_W1"], S["src_b1"]
W2, b2 = S["src_W2"], S["src_b2"]
Vs, cs = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(A, b, l, u):
    Ap, An = np.maximum(A, 0), np.minimum(A, 0)
    return Ap @ l + An @ u + b, Ap @ u + An @ l + b

l1, u1 = affine_bounds(W1, b1, lo, hi)
l2, u2 = affine_bounds(W2, b2, np.maximum(l1, 0), np.maximum(u1, 0))
ly, uy = affine_bounds(Vs, cs, np.maximum(l2, 0), np.maximum(u2, 0))
print("First preactivation interval lower:", l1)
print("First preactivation interval upper:", u1)
print("Second preactivation interval lower:", l2)
print("Second preactivation interval upper:", u2)
print("Output interval bounds:", ly, uy)

xi = 2.0**-36
eta = 2.0**-36
alpha = 2.0**-6
rho = 2.0**-3
delta = 2.0**-28
beta = 2.0**-8
s = delta**2 * beta
d = np.full(3, 4.0)

# q = [alpha*abs(W1*xhat+b1), rho*(xhat+d)].
# The second source preactivation is B*q+e.
B = np.hstack((W2/(2*alpha), (W2 @ W1)/(2*rho)))
e = b2 + W2 @ (b1 - W1 @ d)/2

A1 = np.zeros((6,3))
A1[:3] = xi*np.eye(3)
bt1 = np.zeros(6)

A2 = np.zeros((26,6))
A2[:14,:3] = (alpha/xi)*W1
A2[14:17,:3] = (rho/xi)*np.eye(3)
bt2 = np.zeros(26)
bt2[:14] = alpha*b1
bt2[14:17] = rho*d

# M is an invertible shear, although no matrix inversion is required.
M = np.eye(26)
M[17:24,:17] = beta*B
A3 = delta*M
bt3 = np.zeros(26)
bt3[17:24] = delta*beta*e
bt4 = np.zeros(26)
bt4[17:24] = s*e

A5 = np.zeros((6,26))
A5[:3,17:24] = (eta/(2*s))*Vs
bt5 = np.zeros(6)
bt5[:3] = eta*cs
V = np.zeros((3,6))
V[:,:3] = np.eye(3)/eta
c = np.zeros(3)

tensors = dict(A1=A1,b1=bt1,A2=A2,b2=bt2,A3=A3,b3=bt3,b4=bt4,
               A5=A5,b5=bt5,V=V,c=c)
assert all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e15
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)

# The input sine contracts each coordinate toward zero, which lies in the box.
assert np.all(lo <= 0) and np.all(hi >= 0)
assert np.max(alpha*np.maximum(np.abs(l1),np.abs(u1))) < 1
assert np.all(rho*(lo+d) > 0) and np.all(rho*(hi+d) < 1)

# Exact-real error bounds for replacing identity with small sine/softsign.
xmag = np.maximum(np.abs(lo),np.abs(hi))
dx = xi**2*xmag**3/6
input_error = np.abs(Vs) @ np.abs(W2) @ np.abs(W1) @ dx
H = np.maximum(u2,0)
soft_error = np.abs(Vs) @ (2*s*H**2)
Y = np.maximum(np.abs(ly),np.abs(uy))
sine_error = eta**2*(Y+soft_error)**3/6
print("xi, eta, delta, beta, s:", xi, eta, delta, beta, s)
print("Max triangle argument bounds:",
      np.max(alpha*np.maximum(np.abs(l1),np.abs(u1))),
      np.max(rho*(hi+d)))
print("Input-sine error bound per output:", input_error)
print("Softsign error bound per output:", soft_error)
print("Final-sine error bound per output:", sine_error)
print("Real-arithmetic total error bound:", input_error+soft_error+sine_error)
print("Largest intended softsign argument:", np.max(2*s*H))
print("Maximum absolute submitted entry:",
      max(np.max(np.abs(a)) for a in tensors.values()))
print("Wrote /work/answer.npz")
np.savez("/work/conversion_design.npz", B=B,e=e,xi=xi,eta=eta,
         alpha=alpha,rho=rho,delta=delta,beta=beta,s=s,d=d,
         l1=l1,u1=u1,l2=l2,u2=u2,ly=ly,uy=uy)

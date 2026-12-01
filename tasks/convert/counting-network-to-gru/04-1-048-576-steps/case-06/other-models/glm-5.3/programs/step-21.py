# WHY: Print exact values of the delay-line units (h26,h31), wrap pulse (h32,h41)
# and registers (h39,h36) around the first wrap, to pin down exact semantics.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
i = 4
print(" idx   x2      h26     h31     h32    h41    h39     h36    h25     h0")
for t in range(80,95):
    print(f"{t:4d} {X[i,t,2]:+8.5f} {S[i,t,26]:7.4f} {S[i,t,31]:7.4f} {S[i,t,32]:5.0f} {S[i,t,41]:5.0f} {S[i,t,39]:7.4f} {S[i,t,36]:7.4f} {S[i,t,25]:7.4f} {S[i,t,0]:7.4f}")
print()
print("check identities:")
for t in range(82,92):
    lhs = S[i,t,36]
    rhs = max(S[i,t-1,36] + 0.5*S[i,t-1,39] - 0.5*S[i,t-1,32], 0)
    print(f"t={t}: h36={lhs:.6f} pred={rhs:.6f}")

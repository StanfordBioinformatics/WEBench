# WHY: Construct weights analytically and bound all relevant arguments over the box.
import numpy as np

S = np.load("/work/source_arrays.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2 = S["src_W2"], S["src_b2"]
Vs, cs = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(M, b, lower, upper):
    pos, neg = np.maximum(M, 0), np.minimum(M, 0)
    return pos @ lower + neg @ upper + b, pos @ upper + neg @ lower + b

t1lo, t1hi = affine_bounds(W1, d1, lo, hi)
hlo, hhi = np.maximum(t1lo, 0), np.maximum(t1hi, 0)
s = 2.0**-36
B = 2.0**int(np.ceil(np.log2(np.max(np.abs([t1lo, t1hi])) + 1)))

# In exact arithmetic the recovered hidden units are sin(s*h)/s.
hidden_error = s*s*hhi**3 / 6
output_error = np.abs(Vs) @ (np.abs(W2) @ hidden_error)

# Pad the interval bounds well beyond the analytic sine error.
pad = hidden_error + 1e-9
t2lo, t2hi = affine_bounds(W2, d2, hlo-pad, hhi+pad)
D, d = (Vs @ W2)/2, (Vs @ d2)/2
skiplo, skiphi = affine_bounds(D, d, hlo-pad, hhi+pad)
M = max(1.0, np.max(np.abs([t2lo, t2hi])),
        np.max(np.abs([skiplo, skiphi])))
r = 2.0**(-int(np.ceil(np.log2(4*M))))

A1 = np.zeros((40, 3))
b1 = np.zeros(40)
for offset in (0, 7):
    A1[offset:offset+7] = W1/s
    b1[offset:offset+7] = d1/s
    b1[20+offset:20+offset+7] = 1

# The same diagonal matrix is used by absolute value and sine.
A2 = s*np.eye(20)
b2 = np.zeros(20)
b2[7:14] = B
b3 = np.zeros(20)
b3[7:14] = -s*B

# Recover (sin(s*|t|)+sin(s*t))/(2*s), using constant product factors.
A4 = np.zeros((20, 20))
b4 = np.zeros(20)
for i in range(7):
    A4[i, i] = 1/(2*s)
    A4[i, 7+i] = 1/(2*s)
    b4[10+i] = 1

# First 13 triangle channels give r*|W2*h+d2|.
# Last three remain positive and transmit r*(Vs*(W2*h+d2)/2)+1/2.
A5 = np.zeros((16, 10))
b5 = np.zeros(16)
A5[:13, :7] = r*W2
b5[:13] = r*d2
A5[13:, :7] = r*D
b5[13:] = 0.5+r*d

V = np.zeros((3, 16))
V[:, :13] = Vs/(2*r)
V[:, 13:] = np.eye(3)/r
c = cs - 0.5/r

answer = dict(A1=A1, b1=b1, A2=A2, b2=b2, b3=b3,
              A4=A4, b4=b4, A5=A5, b5=b5, V=V, c=c)
assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           and np.max(np.abs(a)) <= 1e15 for a in answer.values())
np.savez("/work/answer.npz", **answer)
np.savez("/work/conversion_bounds.npz",
         t1lo=t1lo, t1hi=t1hi, hidden_error=hidden_error,
         output_error=output_error, t2lo=t2lo, t2hi=t2hi,
         skiplo=skiplo, skiphi=skiphi, s=s, B=B, r=r)

print("First-layer preactivation intervals:", np.c_[t1lo, t1hi])
print("s, B, r:", s, B, r)
print("Uniform analytic output error from sine (excluding roundoff):", output_error)
print("Triangle absolute-branch bound:", r*np.max(np.abs([t2lo, t2hi])))
print("Triangle linear-branch intervals:", np.c_[0.5+r*skiplo, 0.5+r*skiphi])
print("Largest submitted weight:", max(np.max(np.abs(a)) for a in answer.values()))
print("Saved /work/answer.npz")

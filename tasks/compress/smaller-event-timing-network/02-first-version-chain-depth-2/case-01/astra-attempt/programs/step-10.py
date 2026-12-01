# WHY: Certify the symbolic counter mechanism using parameter identities only.
# No recurrence is executed and no outputs or activations are calculated.
import numpy as np

names = ["x6","p6","e6","x13","p13","e13","xe","pe",
         "A","u","r","d","z","s","D","B"]
idx = np.array([7,15,12,3,16,19,8,5,1,6,2,11,14,18,4,9])
scale = np.array([4,.5,1/16,8,1/8,32,4,4,16,1/16,1/32,1,8,8,32,8])
pos = {name:i for i,name in enumerate(names)}

actual_W = W["W"][np.ix_(idx, idx)] * scale[:,None] / scale[None,:]
actual_b = W["b"][idx] * scale
expected_W = np.zeros((16,16))
expected_b = np.zeros(16)

def equation(name, terms, bias=0):
    i = pos[name]
    for term, coefficient in terms.items():
        expected_W[i, pos[term]] = coefficient
    expected_b[i] = bias

equation("x6",  {"x6":1, "p6":-6}, 1)
equation("p6",  {"x6":1, "p6":-6}, -3)
equation("e6",  {"x6":-1, "p6":6})
equation("x13", {"x13":1, "p13":-13}, 1)
equation("p13", {"x13":1, "p13":-13}, -10)
equation("e13", {"x13":-1, "p13":13})
equation("xe",  {"xe":1, "pe":-6}, 1)
equation("pe",  {"xe":1, "pe":-6}, -3)
equation("A",   {"e6":1, "e13":1}, -1)
equation("u",   {"u":1, "A":1, "r":-7})
equation("r",   {"u":1, "A":1, "r":-7}, -6)
equation("d",   {"r":1})
equation("z",   {"z":1, "d":1, "s":-7})
equation("s",   {"z":1, "d":1, "s":-7}, -6)
equation("D",   {"s":1})
equation("B",   {"pe":1, "s":1}, -1)

unused = np.setdiff1d(np.arange(21), idx)
assert np.array_equal(actual_W, expected_W)
assert np.array_equal(actual_b, expected_b)
assert np.count_nonzero(W["W"][np.ix_(idx, unused)]) == 0
assert np.count_nonzero(W["V"][:, unused]) == 0

expected_V = np.zeros((4,16))
for row, name, coefficient in [(0,"A",5),(1,"B",3),(2,"s",5),(3,"D",4)]:
    expected_V[row, pos[name]] = coefficient
assert np.array_equal(W["V"][:,idx] / scale[None,:], expected_V)

proof = """Normalized mechanism verified exactly against source parameters.
q is the CRT phase of (x6,x13), minus one, modulo 78.
A marks q=0.  xe=(x6+1) modulo 6.
Let U=u-7r and Z=z-7s.
M=((q-1) modulo 78)+78U advances modulo 546; r marks M=0.
d marks M=1.
R=((M-2) modulo 546)+546Z advances modulo 3822; s marks R=0.
Thus s can occur only at q=3, where xe=5 and pe=1.
Consequently B'=relu(pe+s-1)=s=D', and B=D initially.
The target uses ramps (q-1) modulo 78 and (R-1) modulo 3822,
their terminal event flags, and the delayed long event.
These integer clocks stay bounded and use exactly representable arithmetic.
"""
with open("/work/design_proof.txt", "w") as f:
    f.write(proof)
print("All normalized recurrence and readout identities verified.")
print(proof)

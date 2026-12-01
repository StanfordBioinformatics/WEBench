# WHY: Save the integer network and certify a uniform error bound from weights alone, without evaluating any input.
import numpy as np
from fractions import Fraction as F
S = np.load('/work/source_weights.npz')
C = np.load('/work/collapsed2.npz')
A1, a1 = C['R1'][:,:-1], C['R1'][:,-1]
A2, a2 = C['R2'][:,:-1], C['R2'][:,-1]
A3, a3 = np.rint(C['B3']), np.rint(C['c3'])
answer = dict(A1=A1, a1=a1, A2=A2, a2=a2, A3=A3, a3=a3)
for k,v in answer.items():
    assert v.dtype == np.float64
    assert np.all(v == np.rint(v)) and np.max(np.abs(v)) <= 127
np.savez('/work/answer.npz', **answer)

# Exact rational arithmetic on stored floats avoids numerical underestimation
# of the algebraic residuals.
def exact(a):
    a = np.asarray(a)
    return np.array([F(float(t)) for t in a.flat], dtype=object).reshape(a.shape)
def positive(a):
    return np.array([max(F(0),t) for t in a.flat], dtype=object).reshape(a.shape)
W1,b1,W2,b2,W3,b3,D = [exact(S[k]) for k in
                       ['W1','b1','W2','b2','W3','b3','out_scale']]
P1,P2 = exact(C['T1']),exact(C['T2'])
I1,c1,I2,c2,I3,c3 = [exact(answer[k]) for k in ['A1','a1','A2','a2','A3','a3']]
assert all(sum(t != 0 for t in row) == 1 and all(t >= 0 for t in row) for row in P1)
assert all(sum(t != 0 for t in row) == 1 and all(t >= 0 for t in row) for row in P2)
E1, f1 = W1-P1@I1, b1-P1@c1
E2, f2 = W2@P1-P2@I2, b2-P2@c2
E3, f3 = W3@P2-D[:,None]*I3, b3-D*c3
box = np.array([F(4)]*6, dtype=object)
H1 = positive(abs(I1)@box+c1)
H2 = positive(positive(I2)@H1+c2)
u = F(1, 2**53)
def gamma(n):
    return n*u/(1-n*u)
# Uniform bounds on source hidden values minus the transformed candidate
# hidden values. ReLU is 1-Lipschitz.
err1 = abs(E1)@box+abs(f1)
err1 += gamma(14)*(abs(W1)@box+abs(b1))
err2 = abs(W2)@err1+abs(E2)@H1+abs(f2)
err2 += gamma(26)*(abs(W2)@(P1@H1+err1)+abs(b2))
err3 = abs(W3)@err2+abs(E3)@H2+abs(f3)
err3 += gamma(20)*(abs(W3)@(P2@H2+err2)+abs(b3))
# Include rounding when the exact candidate output is multiplied by out_scale.
err3 += gamma(2)*abs(D)*(abs(I3)@H2+abs(c3))
print("Maximum absolute submitted entry:", max(np.max(np.abs(v)) for v in answer.values()))
for name,E,f in [('layer1',E1,f1),('layer2',E2,f2),('output',E3,f3)]:
    print(name, "max exact coefficient residual:",
          float(max(max(abs(E).flat), max(abs(f).flat))))
print("Uniform absolute output-error upper bounds on [-4,4]^6:",
      [float(t) for t in err3])
assert all(t < F(1,1000000) for t in err3)
with open('/work/weight_certificate.txt','w') as f:
    f.write("Uniform weight-derived error bounds, including float64 arithmetic:\n")
    for t in err3:
        f.write(str(t) + "\napproximately " + str(float(t)) + "\n")
print("Saved /work/answer.npz. No network inputs were evaluated.")

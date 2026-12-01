# WHY: Compile the automaton directly into weights and certify numerical error
# using weight algebra and domain-wide bounds, not network evaluations.
import numpy as np
from fractions import Fraction as F
import json

src = np.load("/work/source_arrays.npz")
T0, T1 = src["transition_zero"], src["transition_one"]
initial, accept = src["initial"], src["accept"]
E, offset = src["encoding"], src["offset"]
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)

# Layout: state 0:20; zero gates 20:40; one gates 40:60;
# doubled, shifting input tape 60:92.
S = np.arange(20)
G0 = np.arange(20, 40)
G1 = np.arange(40, 60)
tape = np.arange(60, 92)
repeat = np.repeat(np.arange(16), 2)
D = np.linalg.inv(E)
decode_bias = -(offset @ D)
a = 17.0 / 16.0

U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
R = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, tape] = D[:, repeat]
c[tape] = decode_bias[repeat]
c[S] = initial

R[S, G0] = a
R[S, G1] = a
R[tape[0], G0] = -a
R[tape[0], G1] = a
b[G0] = 1.0 - a
b[G1] = 1.0 - 2.0*a
R[np.ix_(G0, S)] = T0
R[np.ix_(G1, S)] = T1
R[tape[1:], tape[:-1]] = 1.0
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational analysis of the stored floating-point encoding and decoder.
def frac(x):
    return F.from_float(float(x))

Ef = [[frac(E[i, j]) for j in range(16)] for i in range(16)]
Df = [[frac(D[i, j]) for j in range(16)] for i in range(16)]
of = [frac(v) for v in offset]
cf = [frac(v) for v in decode_bias]
zero = F(0)
u = F(1, 2**53)
def gamma(n):
    return n*u / (1-n*u)

# Uniform absolute bounds for q=xE+offset, for every x in [0,1]^16.
qabs = [sum((abs(Ef[i][j]) for i in range(16)), zero) + abs(of[j])
        for j in range(16)]
qerr = [gamma(40)*v for v in qabs]

decode_bounds = []
for j in range(16):
    residual = sum((
        abs(sum((Ef[i][k]*Df[k][j] for k in range(16)), zero)
            - F(int(i == j)))
        for i in range(16)), zero)
    bias_residual = abs(sum((of[k]*Df[k][j] for k in range(16)), zero) + cf[j])
    propagated_q_error = sum((qerr[k]*abs(Df[k][j]) for k in range(16)), zero)
    decoder_rounding = gamma(40) * (
        sum(((qabs[k]+qerr[k])*abs(Df[k][j]) for k in range(16)), zero)
        + abs(cf[j])
    )
    decode_bounds.append(residual + bias_residual
                         + propagated_q_error + decoder_rounding)

delta = max(decode_bounds)
assert delta < F(1, 1000)

# Each gate has at most two nonzero incoming terms.
# If state and tape amplitudes are <=2, its absolute affine term sum is <6.
# gamma(200) conservatively covers the 92-term dot product and bias.
af = F(17, 16)
rho = 6*gamma(200)
error = zero
for transition in range(16):
    error = af*error + af*delta + rho
    # Every false gate has ideal preactivation <= -1/16;
    # every true gate has ideal preactivation 1.
    assert error < F(1, 16)

# Tape shifts and deterministic state routing use only multiplication by
# zero/one and sums with at most one nonzero term, so add no error.
output_bound = error + 2*gamma(200)
assert output_bound < F(1, 10**7)

# Round displayed bounds upward; the assertions above used exact fractions.
def upper_float(v):
    return float(np.nextafter(float(v), np.inf))

certificate = {
    "method": "Exact rational weight residuals and uniform IEEE-float64 bounds",
    "initial_tape_error_bound": upper_float(delta),
    "gate_rounding_bound": upper_float(rho),
    "final_state_error_bound": upper_float(error),
    "output_error_bound": upper_float(output_bound),
    "false_gate_margin": 1/16,
    "behavioral_network_evaluations": 0,
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; parameters:",
      sum(v.size for v in (U, c, R, b, V, d)))

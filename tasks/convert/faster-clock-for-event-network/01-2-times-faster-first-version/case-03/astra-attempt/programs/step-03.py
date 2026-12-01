# WHY: Construct the reclocked network by exact clock/event algebra on the weights;
# no source or candidate recurrence is evaluated.
import numpy as np
from sympy.ntheory.modular import crt

A, b, V, c, initial = [np.array(W[k]) for k in ("W","b","V","c","h0")]
scale = np.ones(21)
for i, s in {3:4,4:1/8,9:4,17:1/8,11:4,18:16,1:2,
             13:1/8,10:16,20:32,14:1/32,5:8,15:1/8,
             19:1/2,2:1/2}.items():
    scale[i] = s
B = scale[:,None] * A / scale[None,:]
d = scale * b
z0 = scale * initial  # coordinate change of the supplied initial-state parameters

def assert_row(i, entries, bias):
    expected = np.zeros(21)
    for j, v in entries.items():
        expected[j] = v
    assert np.array_equal(B[i], expected)
    assert d[i] == bias

# Clock invariant: p=(x-(N-2))_+, x is on the integer cycle 0,...,N-1.
for x,p,N in [(4,3,9),(17,9,10),(11,18,11)]:
    assert_row(x, {x:1,p:-N}, 1)
    assert_row(p, {x:1,p:-N}, 3-N)
    assert 0 < z0[x] < N-1 and z0[p] == 0
assert_row(1, {11:-1,18:11}, 0)       # delayed clock-11 event
assert_row(13, {1:1,9:1}, -1)        # binary AND
assert_row(10, {10:1,13:1,20:-5}, 0)
assert_row(20, {10:1,13:1,20:-5}, -4)
assert_row(14, {20:1}, 0)             # event delay
assert_row(15, {15:1,14:1,5:-6}, 0)
assert_row(5, {15:1,14:1,5:-6}, -5)
assert_row(19, {5:1}, 0)              # event delay
assert_row(2, {3:1,14:1}, -1)         # binary AND

readout = V / scale[None,:]
expected_readout = np.zeros((4,21))
expected_readout[0,19] = 4
expected_readout[1,2] = 2
expected_readout[2,5] = 2
expected_readout[3,20] = 2
assert np.array_equal(readout, expected_readout)
assert np.array_equal(c, [-3,2,0,-3])
assert np.all(z0[[1,2,3,5,9,10,13,14,18,19,20]] == 0)

# A train is represented solely by its period and first-event phase parameters.
# Delay adds to its phase; conjunction uses CRT; counting multiplies its period.
def conjunction(train_a, train_b):
    Ta, pa = train_a
    Tb, pb = train_b
    phase, period = map(int, crt([Ta,Tb], [pa,pb]))
    first_allowed = max(pa,pb)
    if phase < first_allowed:
        phase += ((first_allowed-phase+period-1)//period)*period
    return period, phase

def delay(train, ticks=1):
    return train[0], train[1]+ticks

def count_events(train, modulus, initial_count):
    period, phase = train
    return modulus*period, phase+1+(modulus-initial_count-1)*period

clock9 = (9, 8-int(z0[4]))
clock10 = (10, 9-int(z0[17]))
clock11 = (11, 10-int(z0[11]))
upstream = delay(conjunction(clock10, delay(clock11)))
event5 = count_events(upstream, 5, int(z0[10]))
event6 = count_events(delay(event5), 6, int(z0[15]))
coincidence = delay(conjunction(clock9, delay(event5)))
output_trains = {0:delay(event6), 1:coincidence, 2:event6, 3:event5}
assert all(0 < phase < period for period,phase in output_trains.values())

# Restrict each train to even source ticks. Here all periods are even.
rate = int(W["rate"][0])
assert rate == 2
sampled = {}
for j, (period, phase) in output_trains.items():
    assert period % rate == 0
    if phase % rate == 0:
        sampled[j] = (period//rate, phase//rate)
assert set(sampled) == {1,2,3}

# Each pair implements x'=ReLU(x+1-L*p),
# p'=ReLU(x+1-L*p-(L-2)), with output event p.
target_W = np.zeros((6,6), dtype=np.float64)
target_b = np.zeros(6, dtype=np.float64)
target_V = np.zeros((4,6), dtype=np.float64)
target_h0 = np.zeros(6, dtype=np.float64)
for pair,j in enumerate([3,2,1]):
    L, phase = sampled[j]
    x,p = 2*pair,2*pair+1
    target_W[x,x] = target_W[p,x] = 1
    target_W[x,p] = target_W[p,p] = -L
    target_b[x], target_b[p] = 1, 3-L
    target_h0[x] = L-1-phase
    assert 0 <= target_h0[x] <= L-2
    target_V[j,p] = 2

np.savez("/work/answer.npz", W=target_W, b=target_b, V=target_V,
         c=c.astype(np.float64), h0=target_h0)
np.save("/work/source_input.npy", initial[None,:])
padded = np.zeros((1,21), dtype=np.float64)
padded[0,:6] = target_h0
np.save("/work/target_input.npy", padded)
print("Sampled clock parameters (output: period, phase):", sampled)
print("W:", target_W)
print("b:", target_b)
print("V:", target_V)
print("c:", c)
print("h0:", target_h0)

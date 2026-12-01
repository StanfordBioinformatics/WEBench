# WHY: Analyze the source's hidden states on constant-sign inputs to identify
# each unit's role: constants, counters, automaton logic, delay line, registers.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']  # [12, T, 42]
Y = z['source__outputs']
T = S.shape[1]
names = ["++","+-","-+","--","++c","+-c","-+c","--c","altS1","altS0","altX","LCG"]
# global stats
print("T=",T, "state range", S.min(), S.max())
# find units that are constant across time and sequences
const_units = []
for j in range(42):
    v = S[:,:,j]
    if v.min()==v.max(): const_units.append((j, v[0,0]))
print("constant units:", const_units)
# per unit: range, and whether ever zero
for j in range(42):
    v = S[:,:,j]
    print(f"u{j:2d}: min={v.min():+.4f} max={v.max():+.4f} allzero={np.all(v==0)}")

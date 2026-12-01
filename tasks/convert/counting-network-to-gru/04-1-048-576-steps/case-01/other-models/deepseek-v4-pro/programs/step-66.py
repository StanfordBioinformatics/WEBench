# WHY: Check if source outputs can be produced with h in [-1,1]
import numpy as np

pub = np.load('/work/_public.npz')
V = pub['V']
c = pub['c']

print("c:", c)
for j in range(4):
    max_vh = np.sum(np.abs(V[j]))
    print(f"Output {j}: max |Vh| = {max_vh:.6f}, c={c[j]:.6f}, so output range with h in [-1,1] is [{-max_vh+c[j]:.6f}, {max_vh+c[j]:.6f}]")

# Also load pass_2 outputs to see actual range
import numpy as np
p2 = np.load('/work/pass_2.npz')
outs = p2['source__outputs']  # [16,256,4]
for j in range(4):
    print(f"Actual output {j}: min={outs[:,:,j].min():.6f}, max={outs[:,:,j].max():.6f}")

# WHY: Check output ranges over 4096 steps
import numpy as np
p4 = np.load('/work/pass_4.npz')
outs = p4['source__outputs'][0]  # [4096, 4]
for j in range(4):
    print(f"Output {j}: min={outs[:,j].min():.6f}, max={outs[:,j].max():.6f}")

# WHY: Inspect trajectories of the accumulator units (u0, u36) and the pulse-driven
# read-outs (u25, u39) around counter1 pulse times, to pin down exact semantics.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
i = 4  # sequence "++c"
print(" t |   x2    | u32  u41  u25   u0  | u39   u36 | u16")
for t in list(range(168,180)) + list(range(250,262)) + list(range(335,347)):
    print(f"{t:4d} | {X[i,t,2]:+.4f} | {S[i,t,32]:5.0f} {S[i,t,41]:5.0f} {S[i,t,25]:6.3f} {S[i,t,0]:6.4f} | {S[i,t,39]:6.3f} {S[i,t,36]:6.3f} | {S[i,t,16]:4.0f}")
print()
print("u36 full trajectory (nonzero runs), seq4:")
v = S[i,:,36]
tz = np.where(v>0)[0]
print("first 40 positive idx:", tz[:40])
print("values:", v[tz[:40]])
print("u0 first 40 positive idx:", np.where(S[i,:,0]>0)[0][:40])
print("u0 values:", S[i,:,0][np.where(S[i,:,0]>0)[0][:40]])

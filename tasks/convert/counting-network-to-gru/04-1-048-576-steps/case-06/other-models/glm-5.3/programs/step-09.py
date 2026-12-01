# WHY: Look at trajectories of key units under constant-sign inputs, which should
# reveal the automaton and counter structure clearly.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']
T = S.shape[1]
names = ["++","+-","-+","--","++c","+-c","-+c","--c","altS1","altS0","altX","LCG"]
print("u41 (max 680):")
for i in range(12):
    print(names[i], S[i,:24,41].astype(int))
print("\nu16 (max 48):")
for i in range(12):
    print(names[i], S[i,:24,16].astype(int))
print("\nu2, u3, u6 (small):")
for j in (2,3,6):
    print(f"u{j}:")
    for i in range(12):
        print(" ", names[i], S[i,:20,j])

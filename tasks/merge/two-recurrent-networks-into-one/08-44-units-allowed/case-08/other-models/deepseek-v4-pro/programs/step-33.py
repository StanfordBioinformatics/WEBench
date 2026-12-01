# WHY: Debug the first candidate: compare outputs step-by-step for one sequence to see where errors come from.
import numpy as np

pass2 = np.load('/work/pass_2.npz')
pass1 = np.load('/work/pass_1.npz')

cand_out = pass2['answer__outputs']  # (8, 256, 8)
A_out = pass1['A__outputs']  # (8, 256, 4)
B_out = pass1['B__outputs']

# Compare first sequence, first 10 steps
for t in range(10):
    print(f"Step {t}:")
    print("  A true:", A_out[0, t, :])
    print("  A cand:", cand_out[0, t, 0:4])
    print("  B true:", B_out[0, t, :])
    print("  B cand:", cand_out[0, t, 4:8])

# Check if candidate outputs are constant or zero?
print("\nA cand mean:", np.mean(cand_out[:,:,0:4]), "std:", np.std(cand_out[:,:,0:4]))
print("A true mean:", np.mean(A_out), "std:", np.std(A_out))
print("B cand mean:", np.mean(cand_out[:,:,4:8]), "std:", np.std(cand_out[:,:,4:8]))
print("B true mean:", np.mean(B_out), "std:", np.std(B_out))

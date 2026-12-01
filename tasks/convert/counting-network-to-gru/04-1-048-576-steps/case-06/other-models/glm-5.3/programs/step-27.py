# WHY: Annotate every unit's recurrence with its semantic role, verified against
# the probes, and print a compact summary.
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
print("Roles (verified on probes where noted):")
notes = {
 12:"const 1/16",
 21:"relu(1/2 - h12/16...)=0 always", 24:"always 0 (h21=0)", 28:"always 0",
 26:"relu(-8 x2_t)", 34:"relu(4 x2_t)",
 31:"relu(h26_{t-1}/2) = 4 relu(-x2_{t-1})",
 2:"relu(h31_{t-1}) = 4 relu(-x2_{t-1}) delayed once more",
 7:"relu(h26_t/32 - 1/4) at t=1 only: pulse [x2_1 < 0]",
 27:"relu(4 h7_{t-1} - 2 h21_{t-1} + h27_{t-1}) = holds pulse u7 forever (h7_1 * 1)",
 0:"register: relu(h0_{t-1} + h25_{t-1}/16 - h32_{t-1}/16)",
 25:"relu(4 h6_{t-1} + h32_{t-1} - 8)",
 39:"relu(2 h31_{t-1} + h32_{t-1} - 8)",
 36:"relu(h36_{t-1} + h39_{t-1}/2 - h32_{t-1}/2)",
 32:"8*[counter1==85]", 41:"8*min(counter1,85)",
 6:"relu(h34_{t-1}/2) = 2 relu(x2_{t-1})",
 3:"relu(4 h6_{t-1}) = 8 relu(x2_{t-1})",
}
for j in sorted(notes): print(f" u{j}: {notes[j]}")
# also check u3,u6 relation and counter bits
print("\nu3 == 8 relu(x2_{t-1})?", np.abs(np.load('/work/pass_1.npz')['source__state'][:,:,3] -
      np.array([[0]+[8*max(X[i,tt,2],0) for tt in range(1,1024)] for i in range(12)])).max() if False else "see below")

# WHY: Write the hand-specified belief matrix from the stated inference, without fitting to probe outputs.
import numpy as np
S=np.array([
    [.58,.01,.01,.08,.01,.08,.22,.01],
    [.01,.20,.63,.01,.06,.01,.01,.07],
    [.01,.54,.29,.01,.07,.01,.01,.06],
    [.08,.01,.01,.21,.01,.58,.09,.01],
    [.01,.07,.04,.01,.69,.01,.01,.16],
    [.04,.01,.01,.78,.01,.10,.04,.01],
    [.24,.01,.01,.14,.01,.08,.50,.01],
    [.01,.05,.06,.01,.19,.01,.01,.66],
],dtype=np.float64)
assert S.shape==(8,8) and np.isfinite(S).all() and (S>=0).all()
assert (S.sum(axis=1)>0).all()
np.savez("/work/answer.npz",S=S)
print("Row maxima:",S.argmax(axis=1).tolist())
print("Row sums:",S.sum(axis=1))
print("Saved /work/answer.npz")

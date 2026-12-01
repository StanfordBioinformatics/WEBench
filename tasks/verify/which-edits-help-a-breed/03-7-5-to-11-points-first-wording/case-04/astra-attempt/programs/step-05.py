# WHY: Support-prefix analysis: summarize signs on the strongest target-supporting weight coordinates and save the inferred verdicts.
import numpy as np
F = np.asarray(W["fc2_w"])
targets = [1,12,19,16,3,6,7,14,5,13]
raises = []
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    order = np.argsort(F[c])[::-1]
    support = []
    for k in order:
        if F[c,k] <= 0 or abs(D[c,k]) <= .005:
            break
        support.append(k)
    support = np.asarray(support, dtype=int)
    assert len(support) > 0
    signs = np.sign(D[c,support])
    assert np.all(signs == signs[0])
    verdict = float(signs[0] > 0)
    raises.append(verdict)
    print("edit",j,"support size",len(support),
          "target delta range",D[c,support].min(),D[c,support].max(),
          "verdict",verdict)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        if r != c:
            assert np.all(np.sign(D[c,support]-D[r,support]) == signs)
            print(" competitor",r,"margin delta range",
                  (D[c,support]-D[r,support]).min(),
                  (D[c,support]-D[r,support]).max())
raises = np.asarray(raises, dtype=np.float64)
assert np.array_equal(raises, [0,1,1,1,0,1,1,0,1,0])
np.savez("/work/answer.npz", raises=raises)
print("Saved /work/answer.npz:", raises)

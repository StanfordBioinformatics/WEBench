# WHY: Select 8 diverse probes (covering both redirected and preserved breeds) from probes_1..4.npy into /work/verify_8.npy for an end-to-end EXECUTE verification of /work/answer.npz.
import numpy as np

Xs, Ys = [], []
for p in [1, 2, 3, 4]:
    Xs.append(np.load(f'/work/probes_{p}.npy'))
    Ys.append(np.load(f'/work/pass_{p}.npz')['source__outputs'])
X64 = np.concatenate(Xs, axis=0)
Y64 = np.concatenate(Ys, axis=0)
orig_p = np.argmax(Y64, axis=1)

# Pick 8 probes spanning distinct high-confidence breeds in both R and T:
# (e.g. Bombay(2), EgypMau(4), Ragdoll(5), Pomeranian(17), Newfoundl(16) in R; Birman(1), Bengal(0), BritShort(3) in T)
target_breeds = [2, 4, 5, 17, 16, 1, 0, 3]
chosen = []
for b in target_breeds:
    idxs = np.where(orig_p == b)[0]
    assert len(idxs) > 0, f"No probe for breed {b}"
    # Pick highest top-1 logit for that breed
    best = idxs[np.argmax(Y64[idxs, b])]
    chosen.append(int(best))

X8 = X64[chosen]
np.save('/work/verify_8.npy', X8)
print("Saved /work/verify_8.npy with indices", chosen, "and source top-1 breeds", [int(orig_p[i]) for i in chosen])

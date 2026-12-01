# WHY: build 5 probe batches (8 procedural breed-coloured drawings each, 2 per breed overall; synthetic, not photographs) to compare the already-built candidate with the source's own decisions through EXECUTE
import numpy as np, sys
sys.path.insert(0, '/work')
import pets
rng = np.random.default_rng(7)
order = np.array([b for b in range(20) for _ in range(2)])
perm = rng.permutation(40); order = order[perm]
X = np.stack([pets.to_input(pets.draw(int(b), rng)) for b in order]).astype(np.float64)
np.save('/work/probe_labels.npy', order)
for i in range(5):
    np.save(f'/work/probe_b{i+1}.npy', X[8*i:8*i+8])
print(order.reshape(5,8)); print(X.shape, X.min(), X.max())

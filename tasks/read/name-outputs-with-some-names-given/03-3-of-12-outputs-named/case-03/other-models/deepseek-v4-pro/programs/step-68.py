# WHY: Generate 16 random perturbations of the best sensitivity inputs for each unit to improve via random search.
import numpy as np

sens = np.load('/work/sens_inputs.npy')  # (12, 12288)
best_x = np.load('/work/best_x.npy')  # (12, 12288)
best_logit = np.load('/work/best_logit.npy')  # (12,)

# For each unit, generate 2 new candidates: add noise, and scale by random factor
np.random.seed(42)
candidates = []
for u in range(12):
    base = best_x[u]
    # candidate 1: add Gaussian noise with std = 0.1 * max abs
    noise = np.random.randn(12288).astype(np.float64) * 0.1 * np.max(np.abs(base))
    cand1 = base + noise
    cand1 = np.clip(cand1, -2, 2)
    candidates.append(cand1)
    # candidate 2: scale by factor in [0.5, 1.5]
    scale = np.random.uniform(0.5, 1.5)
    cand2 = base * scale
    cand2 = np.clip(cand2, -2, 2)
    candidates.append(cand2)

candidates = np.array(candidates)  # (24, 12288)
np.save('/work/candidates1.npy', candidates)
print("Candidates shape:", candidates.shape)

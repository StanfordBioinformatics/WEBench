# Let's also compute the expected loss under the Gaussian model for each candidate using the analytic formula.
def expected_loss(W, b):
    G = mu @ W.T + b  # (20,10)
    P = softmax(G, axis=1)
    f = logsumexp(G, axis=1)
    term1 = - (np.sum(W[breed_to_class] * mu, axis=1) + b[breed_to_class])  # for each breed i, correct merged class
    # Wait, we need to map breed to merged class. The correct merged class for breed i is breed_to_class[i].
    # But we have 20 breeds; for each breed i, the target class is c_i.
    # We'll average over breeds with equal weight (assuming uniform prior over breeds).
    c_idx = np.array([breed_to_class[i] for i in range(n_breeds)])
    term1 = - (np.sum(W[c_idx] * mu, axis=1) + b[c_idx])  # (20,)
    # A_i = P_i @ norms_sq_W
    W_norms_sq = np.sum(W**2, axis=1)
    A = P @ W_norms_sq
    V = P @ W
    B = np.sum(V**2, axis=1)
    term2 = f + (sigma2/2) * (A - B)
    loss = np.mean(term1 + term2)
    return loss

print("\nExpected loss under Gaussian model:")
for name, (W, b) in candidates.items():
    loss = expected_loss(W, b)
    print(f"  {name:12s}: loss={loss:.6f}")

# Compute the average cosine between all pairs of breeds (not just paired) after centering.
centered_norms = np.linalg.norm(centered_w, axis=1)
centered_normed = centered_w / centered_norms[:, None]
cos_all = centered_normed @ centered_normed.T
print("All-pair cosines after centering:")
for i in range(20):
    for j in range(i+1,20):
        if cos_all[i,j] > 0.5 or cos_all[i,j] < -0.3:
            print(f"  {i:2d}-{j:2d}: {cos_all[i,j]:.4f}")

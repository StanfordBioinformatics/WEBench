# WHY: Analyze head-weight distributions and their alignment with fc1 weight statistics, without computing activations.
import numpy as np
F = W["fc2_w"]; H = W["fc1_w"]; b = W["fc1_b"]
stats = {
    "fc1_mean": H.mean(axis=1),
    "fc1_norm": np.linalg.norm(H, axis=1),
    "fc1_bias": b,
    "fc2_col_norm": np.linalg.norm(F, axis=0),
    "fc2_col_mean": F.mean(axis=0),
}
for k,v in stats.items():
    print(k, "quantiles", np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),5))
print("Per-row quantiles:")
for j in range(12):
    print(j, np.round(np.quantile(F[j],[.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99]),5))
for k in ["fc1_mean","fc1_norm","fc1_bias","fc2_col_norm"]:
    order = np.argsort(stats[k])
    print("\nColumn quartiles by", k)
    for ids in np.array_split(order,4):
        print("range", np.round([stats[k][ids].min(),stats[k][ids].max()],5),
              "\n means", np.round(F[:,ids].mean(axis=1),5))
print("\nColumns with largest fc1 means: index, fc1_mean, bias, fc2 weights")
for i in np.argsort(H.mean(axis=1))[-24:]:
    print(i, round(H[i].mean(),4), round(b[i],4), np.round(F[:,i],4))
print("fc1 singular values", np.round(np.linalg.svd(H,compute_uv=False)[::8],4))

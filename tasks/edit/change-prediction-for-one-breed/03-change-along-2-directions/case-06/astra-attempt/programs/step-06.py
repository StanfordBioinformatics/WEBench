# WHY: Analyze weight-only neuron redundancy and summarize previously measured features.
import numpy as np
w = np.load("/work/weights.npz")
A = np.c_[w["fc1_w"],w["fc1_b"]]
B = w["fc2_w"]
P = np.eye(4) - np.ones((4,4))/4
C = P @ B
dest_margin = C[1] - np.max(C[[0,2,3]],axis=0)
pairs = []
for j in range(128):
    if dest_margin[j] <= 0: continue
    for k in range(128):
        if k == j: continue
        c = np.dot(C[:,k],C[:,j])/np.dot(C[:,k],C[:,k])
        if c <= 0: continue
        # Bound contributions from output-column mismatch and ReLU nonadditivity.
        t = max(0., np.dot(A[k],A[j])/np.dot(A[k],A[k]))
        colerr = np.linalg.norm(C[:,j]-c*C[:,k])*np.linalg.norm(A[j])
        reluerr = 2*c*np.linalg.norm(C[:,k])*np.linalg.norm(A[j]-t*A[k])
        bound = colerr + reluerr
        cos_a = np.dot(A[k],A[j])/(np.linalg.norm(A[k])*np.linalg.norm(A[j]))
        cos_b = np.dot(C[:,k],C[:,j])/(np.linalg.norm(C[:,k])*np.linalg.norm(C[:,j]))
        pairs.append((bound/dest_margin[j],j,k,c,cos_a,cos_b,bound))
pairs.sort()
print("Weight-only merge rankings [relative bound,j,k,c,cosA,cosB,bound]:")
print(np.array(pairs[:15]))
ps = [np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
print("Result keys:", ps[0].files)
G = np.concatenate([p["source__features"] for p in ps])
L = np.concatenate([p["source__outputs"] for p in ps])
H = np.concatenate([p["source__hidden"] for p in ps])
breed = np.r_[np.full(4,9),w["close_breeds"],w["unrelated_breeds"]].astype(int)
np.savez("/work/source_measurements.npz", G=G,L=L,H=H,breed=breed)
print("Observed predictions by breed:")
for b in range(16):
    ix = breed == b
    print(b, np.argmax(L[ix],axis=1), "feature norms", np.round(np.linalg.norm(G[ix],axis=1),2))
means = np.stack([G[breed == b].mean(axis=0) for b in range(16)])
global_mean = means.mean(axis=0)
print("Breed-centered feature mean norms:",np.round(np.linalg.norm(means-global_mean,axis=1),2))
print("Target mean norm:",np.linalg.norm(means[9]))
print("Feature second-moment eigenvalues:",np.round(np.linalg.eigvalsh((G-global_mean).T@(G-global_mean)/len(G))[-16:],2))

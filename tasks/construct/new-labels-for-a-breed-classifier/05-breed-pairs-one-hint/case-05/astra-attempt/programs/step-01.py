# WHY: Inspect weight-only structure to guide an analytic merged-class output layer.
import numpy as np
pairs = [(13,17),(1,5),(8,9),(10,11),(0,4),(12,19),(6,7),(2,3),(15,18),(14,16)]
print("Available arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
np.savez("/work/weights_head.npz", A=A, b=b, F=F, fb=fb)
for name in W:
    x = np.asarray(W[name])
    print(name, x.shape, "min/max", float(x.min()), float(x.max()),
          "mean/std", float(x.mean()), float(x.std()))
print("Output biases:", b)
print("Output row norms:", np.linalg.norm(A,axis=1))
print("Output row sums:", A.sum(axis=1))
print("Output column means, percentiles:", np.percentile(A.mean(axis=0),[0,10,25,50,75,90,100]))
print("fc1 bias percentiles:", np.percentile(fb,[0,10,25,50,75,90,100]))
print("Pair comparisons: indices, cosine, difference norm, mean-row norm")
for i,j in pairs:
    print(i,j,float(A[i]@A[j]/np.linalg.norm(A[i])/np.linalg.norm(A[j])),
          float(np.linalg.norm(A[i]-A[j])), float(np.linalg.norm((A[i]+A[j])/2)))
print("Top positive breed coefficients for each fc1 unit:")
for k in range(128):
    ix = np.argsort(A[:,k])[-4:][::-1]
    print(k, [(int(i),round(float(A[i,k]),4)) for i in ix],
          "F norm",round(float(np.linalg.norm(F[k])),4),"bias",round(float(fb[k]),4))

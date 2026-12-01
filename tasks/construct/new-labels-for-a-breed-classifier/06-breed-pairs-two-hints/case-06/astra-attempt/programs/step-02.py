# WHY: Compare weight-only summaries of the proposed coordinatewise-max merge;
# this does not evaluate the network or use activation examples.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
pairs = np.array([[10,11],[5,6],[14,19],[15,17],[3,4],
                  [0,1],[16,18],[8,9],[12,13],[2,7]])
M = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
mb = np.maximum(b[pairs[:,0]], b[pairs[:,1]])
print("Source rows: mean, std, fraction positive, bias")
print(np.round(np.column_stack([A.mean(1),A.std(1),(A>0).mean(1),b]),5))
print("Merged rows: mean, std, fraction positive, bias")
print(np.round(np.column_stack([M.mean(1),M.std(1),(M>0).mean(1),mb]),5))
print("fc1 row norm quantiles:",
      np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 positive coefficient fraction quantiles:",
      np.quantile((F>0).mean(1),[0,.1,.25,.5,.75,.9,1]))
print("Coefficient dominance, smallest difference over both paired rows:",
      min((M-A[pairs[:,0]]).min(), (M-A[pairs[:,1]]).min()))
print("Bias dominance, smallest difference over both paired biases:",
      min((mb-b[pairs[:,0]]).min(), (mb-b[pairs[:,1]]).min()))

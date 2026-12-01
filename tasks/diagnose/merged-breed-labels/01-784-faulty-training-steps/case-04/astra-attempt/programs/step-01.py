# WHY: Compare output-row weight statistics and biases to identify labels suppressed by merged-label training.
import numpy as np
print("W keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Bombay","British Shorthair","Egyptian Mau",
         "Great Pyrenees","Havanese","Maine Coon","Russian Blue","Samoyed",
         "Sphynx","Wheaten Terrier"]
centered = F - F.mean(axis=0, keepdims=True)
print("unit breed bias mean std norm positive_fraction centered_mean centered_norm")
for i, name in enumerate(names):
    print(i, name, *[round(float(v), 6) for v in
        [b[i], F[i].mean(), F[i].std(), np.linalg.norm(F[i]),
         np.mean(F[i] > 0), centered[i].mean(), np.linalg.norm(centered[i])]])
print("fc1 weight range:", np.min(W["fc1_w"]), np.max(W["fc1_w"]))
print("fc1 bias summary:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))

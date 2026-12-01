# WHY: Check the stability of predefined anchor contrasts using only weight coordinates.
import numpy as np
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
rng = np.random.default_rng(4821)
def cosine(D):
    return (D @ D.T) / np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1))
def contrasts(C):
    # Positive values favor the provisional assignment.
    return np.array([
        (C[1,0]+C[1,9]) - (C[6,0]+C[6,9]),
        (C[1,0]+C[1,9]) - (C[10,0]+C[10,9]),
        C[10,11]-C[6,11],
        (C[3,5]+C[3,7])-max(C[u,5]+C[u,7] for u in [1,6,8,10]),
        C[8,4]-max(C[u,4] for u in [1,3,6,10]),
    ])
labels = [
    "Boxer anchors: unit 1 over 6",
    "Boxer anchors: unit 1 over 10",
    "Basset anchor: unit 10 over 6",
    "Cat anchors: unit 3 over other unnamed units",
    "Samoyed anchor: unit 8 over other unnamed units",
]
for name,D in [("fc2",F),("fc2@fc1",F@A)]:
    values = contrasts(cosine(D))
    subsamples = []
    for _ in range(2000):
        idx = rng.choice(D.shape[1],size=D.shape[1]//2,replace=False)
        subsamples.append(contrasts(cosine(D[:,idx])))
    subsamples = np.asarray(subsamples)
    print(name)
    for k,label in enumerate(labels):
        print(label, "full =",round(float(values[k]),4),
              "fraction positive in coordinate subsets =",round(float(np.mean(subsamples[:,k]>0)),4))
print("These are weight-coordinate stability measures, not accuracy estimates.")

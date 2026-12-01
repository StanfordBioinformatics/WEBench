# WHY: Encode the inferred breed permutation from head geometry and weight-only
# composite-filter analyses, and verify the score matrix's structural properties.
import numpy as np
from scipy.optimize import linear_sum_assignment
names=["Basset Hound","Birman","Boxer","British Shorthair","Egyptian Mau",
       "English Cocker Spaniel","Pomeranian","Ragdoll","Russian Blue",
       "Shiba Inu","Siamese","Wheaten Terrier"]
# Unit -> listed-breed index.
mapping=np.array([9,10,3,0,6,5,4,11,7,8,1,2])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1.0
assert np.array_equal(np.sort(mapping),np.arange(12))
assert np.isfinite(S).all()
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,mapping)
np.savez("/work/answer.npz",S=S)
for u,j in enumerate(mapping):
    print(f"{u}: {names[j]} (listed index {j})")
with np.load("/work/answer.npz") as z:
    print("Saved keys:",z.files,"shape:",z["S"].shape,"dtype:",z["S"].dtype)

# WHY: Prepare additional independent validation batches and verify the submission matches the tested design.
import numpy as np
x=np.load("/work/test_inputs.npy")
for b in range(4):
    np.save(f"/work/validation_{b}.npy",x[5+5*b:10+5*b])
a=np.load("/work/answer.npz")
b=np.load("/work/shared_linear.npz")
print("Submission identical to tested design:",
      a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files))
print("Prepared four batches of five sequences.")

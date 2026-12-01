# WHY: Compare already-returned EXECUTE outputs and audit the saved file; no network evaluation or weight tuning.
import numpy as np
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
print("Pass 1 keys:",p1.files)
print("Pass 2 keys:",p2.files)
a=p1["answer__outputs"]
b=p2["folding_reference__outputs"]
print("Maximum absolute logit difference:",np.max(np.abs(a-b)))
print("Folding-check argmax agreement:",np.sum(a.argmax(axis=1)==b.argmax(axis=1)),"of",len(a))
Z=np.load("/work/answer.npz")
changed=[k for k in Z.files if not np.array_equal(Z[k],W[k])]
print("Changed arrays:",changed)
print("Array count:",len(Z.files))
assert set(changed)=={"conv1_w","bn1_mean","bn1_var"}
assert len(Z.files)==35
assert np.max(np.abs(a-b))<1e-4
print("No weights changed after EXECUTE.")

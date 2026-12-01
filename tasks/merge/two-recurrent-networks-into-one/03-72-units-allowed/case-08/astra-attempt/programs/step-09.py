# WHY: Select an already-built candidate from the comparison and prepare independent validation batches; no fitting or weight modification.
import numpy as np
import shutil
shutil.copyfile("/work/filter_split42.npz","/work/answer.npz")
X=np.load("/work/inputs.npy")
for batch in range(5):
    start=5+5*batch
    path=f"/work/validation_{batch}.npy"
    np.save(path,X[start:start+5])
    print(path,"input indices",start,"through",start+4)
a=np.load("/work/answer.npz")
b=np.load("/work/filter_split42.npz")
print("Identical to pre-execution candidate:",all(np.array_equal(a[k],b[k]) for k in a.files))

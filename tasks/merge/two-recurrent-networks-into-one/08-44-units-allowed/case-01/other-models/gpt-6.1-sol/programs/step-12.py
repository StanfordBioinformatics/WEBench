# WHY: Select an already-built analytic candidate without refitting, and partition fresh validation inputs for EXECUTE limits.
import numpy as np, shutil
shutil.copyfile("/work/candidate_static.npz","/work/answer.npz")
x=np.load("/work/validation.npy")
for i in range(12):
    np.save(f"/work/val8_{i:02d}.npy",x[8*i:8*(i+1)])
for i in range(6):
    np.save(f"/work/val16_{i:02d}.npy",x[16*i:16*(i+1)])
np.savez("/work/validation_plan.npz",
         source_passes=np.arange(3,15),
         candidate_passes=np.arange(15,21))
print("Prepared 96 independent validation sequences; answer is the unchanged static-sensitivity reduction.")

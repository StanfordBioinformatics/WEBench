# WHY: Select an already-built candidate from the comparison; preserve its weights exactly.
import shutil, hashlib, json
shutil.copyfile("/work/cand_a12.npz","/work/answer.npz")
with open("/work/selection.json","w") as f:
    json.dump({"candidate":"cand_a12","comparison":"/work/comparison80.json",
               "validation_start_pass":17,"validation_batches":list(range(4,21))},f)
for p in ("/work/cand_a12.npz","/work/answer.npz"):
    print(p,hashlib.sha256(open(p,"rb").read()).hexdigest())

# WHY: Summarize already-returned logits against labels for reporting only,
# and verify the submitted arrays. This neither runs nor modifies a network.
import numpy as np, hashlib
y = np.load("/work/fewshot_y.npy").astype(int)
outputs = {}
for p in range(1,8):
    z = np.load(f"/work/pass_{p}.npz")
    if p == 1:
        print("EXECUTE result keys",z.files)
    for k in z.files:
        outputs.setdefault(k,[]).append(z[k])
for k,parts in outputs.items():
    a = np.concatenate(parts,axis=0)
    if a.shape == (50,10):
        correct = a.argmax(axis=1)==y
        print(k, "correct",int(correct.sum()),"/",len(y),
              "accuracy",float(correct.mean()),
              "finite",bool(np.isfinite(a).all()))
s = np.load("/work/source_arrays.npz")
a = np.load("/work/answer.npz")
print("submission",[(k,a[k].shape,str(a[k].dtype),
                       bool(np.isfinite(a[k]).all())) for k in a.files])
print("unchanged downstream tensors",
      {k:bool(np.array_equal(a[k],s[k])) for k in ["W2","b2","W3","b3"]})
print("answer sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())

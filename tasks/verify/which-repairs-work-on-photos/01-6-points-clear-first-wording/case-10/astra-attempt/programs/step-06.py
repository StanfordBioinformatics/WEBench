# WHY: Test whether an edit is a scaled difference of float32-trained head weights, using quantization residuals only.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
B=z["B"];D2=z["D2"]
# Bias excluded because candidate 1 has a separately identified bias alteration.
b=B[:,:-1].ravel()
d=D2[6,:,:-1].ravel()
scales=np.arange(1,2001,dtype=np.float64)/1000
results=[]
for a in scales:
    x=b+d/a
    err=np.abs(x-x.astype(np.float32).astype(np.float64))
    ulp=np.abs(np.spacing(x.astype(np.float32)).astype(np.float64))
    normalized=err/ulp
    results.append((np.mean(normalized),a,np.max(err),np.mean(err)))
print("Best reconstructed-weight quantization scales for candidate 6:")
for x in sorted(results)[:25]: print(x)
results2=[]
for a in scales:
    x=d/a
    err=np.abs(x-x.astype(np.float32).astype(np.float64))
    ulp=np.abs(np.spacing(x.astype(np.float32)).astype(np.float64))
    results2.append((np.mean(err/ulp),a,np.mean(err)))
print("Best edit-quantization scales for candidate 6:")
for x in sorted(results2)[:15]: print(x)
print("Source float32 residual",np.max(np.abs(b-b.astype(np.float32).astype(np.float64))))
# Repeat the same test on the other output-edit families.
for j in [0,3,4,5,9]:
    d=D2[j,:,:-1].ravel()
    rr=[]
    for a in np.arange(1,401)/100:
        x=b+d/a
        ulp=np.abs(np.spacing(x.astype(np.float32)).astype(np.float64))
        rr.append((np.mean(np.abs(x-x.astype(np.float32).astype(np.float64))/ulp),a))
    print("family",j,"best",sorted(rr)[:5])

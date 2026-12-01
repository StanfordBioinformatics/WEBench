# WHY: Summarize saved EXECUTE outputs descriptively, without fitting weights, inputs, or answer entries.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
banks=[0,1,2,3,4,20,21,22,23,10,11,12]
records=[]
for p,b in enumerate(banks,1):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1:print("Saved result keys:",z.files)
    key=next(k for k in z.files if 'outputs' in k)
    out=z[key].reshape(2,8,8)
    for r in range(2):
        for j in range(8):
            records.append((b,2*b+r,j,out[r,j]))
np.savez('/work/executed_probe_index.npz',banks=np.array(banks))
for title,bs in [('close face',range(0,10)),('bust',range(10,20)),('whole animal',range(20,30)),('all',range(50))]:
    print("\n",title)
    for j in range(8):
        a=np.stack([o for b,r,k,o in records if b in bs and k==j])
        print(j,"n",len(a),"mean p",softmax(a,axis=1).mean(0),
              "top counts",np.bincount(a.argmax(1),minlength=8))
print("\nCat diagnostics split by predeclared coat variants (not filtered by output):")
for j in [2,5,6,7]:
    div=5 if j==5 else 4
    for rem in range(div):
        a=np.stack([o for b,r,k,o in records if k==j and r%div==rem])
        print(j,"variant",rem,"n",len(a),"mean logits",a.mean(0))

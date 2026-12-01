# WHY: Test numerical provenance of weight edits using float32 checkpoint quantization, without evaluating network behavior.
import numpy as np
Z=np.load("/work/heads.npz")
A=Z["A2"]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
print("source max float32 error",np.max(np.abs(A-A.astype(np.float32).astype(float))))
for j in (0,3,4,6,8):
    D=Z[f"D2_{j}"]
    scores=[]
    for t in np.arange(1,401)/100:
        B=A+D/t
        R=B-B.astype(np.float32).astype(float)
        # Normalize by a representative float32 spacing, and also report exact fraction.
        sc=np.mean(np.abs(R))
        frac=np.mean(np.abs(R)<2e-13)
        scores.append((sc,t,frac,np.max(np.abs(R))))
    print("\ncand",j,"best scales by float32 proximity")
    for x in sorted(scores)[:12]: print(x)
    print("selected scales")
    for t in (.29,.34,.4,.5,.6,.69,.7,.8,.875,1.,1.17):
        B=A+D/t
        R=B-B.astype(np.float32).astype(float)
        print(t,np.mean(abs(R)),np.mean(abs(R)<2e-13))

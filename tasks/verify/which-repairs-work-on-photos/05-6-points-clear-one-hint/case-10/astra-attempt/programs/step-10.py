# WHY: Check output-gauge invariants and dyadic weight precision, using only head matrices.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=200)
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
for j in [0,1,4,5,6]:
    D=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    if j==1: D[3,-1]-=.525
    if j==5: D[[1,3,6],-1]+=1.2
    s=B.mean(0); t=D.mean(0)
    scale=-s@t/(t@t)
    print(j,"common-row zeroing inverse scale",scale,
          "relative residual",np.linalg.norm(s+scale*t)/np.linalg.norm(s),
          "source/result grand means",B[:,:128].mean(),(B+D)[:,:128].mean())
    rows=[0,1,2,5,6,7,10,11] if j==4 else list(range(12))
    b=B[rows,:128]; d=D[rows,:128]
    scores=[]
    # Gauge-free differences would retain a fine dyadic lattice for an original float32 target.
    for strength in np.arange(.1,3.0001,.0025):
        X=b+d/strength
        diff=X[1:]-X[:1]
        z=diff.ravel()*2**30
        residual=np.abs(z-np.rint(z))
        scores.append((float(np.mean(residual<.0001)),float(np.mean(residual)),float(strength)))
    scores.sort(key=lambda v:(-v[0],v[1]))
    print("best gauge-free fingerprints (near-lattice fraction, mean residual, strength)",scores[:6])

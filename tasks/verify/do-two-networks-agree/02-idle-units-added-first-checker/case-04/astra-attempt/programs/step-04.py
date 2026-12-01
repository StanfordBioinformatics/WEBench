# WHY: Inspect algebraic gate expressions and interval bounds to choose a valid bounding/optimization method.
import numpy as np
s=dict(np.load("/work/algebra.npz"))
c=dict(np.load("/work/certificate.npz"))
for l in (1,2,3):
    R=s[f"reps{l}"]
    print("\nLAYER",l,"representatives",R.shape[0])
    for k in (0,1,2,3,10, min(69,len(R)-1)):
        r=R[k]
        ids=np.flatnonzero(r)
        print("group",k,"const",r[0],"x nz",np.count_nonzero(r[1:17]),
              "g +/-",np.count_nonzero(r[17:]>0),np.count_nonzero(r[17:]<0),
              "coefficient range",(r[17:].min(),r[17:].max()),
              "upper",s["high"][17+(l-1)*512+k])
        if l==1:
            print("expression",r[:17])
    print("constant percentiles",np.percentile(R[:,0],[0,10,25,50,75,90,100]))
    print("positive g counts",np.unique((R[:,17:]>0).sum(axis=1), return_counts=True))
    print("negative g counts",np.unique((R[:,17:]<0).sum(axis=1), return_counts=True))
for n in ("A","B"):
    for l in (2,3):
        k=c[n.lower()+"_kind"][l-1]
        print(n,l,"kind2 lo percentiles",np.percentile(s[f"{n}_lo{l}"][k==2],[0,25,50,75,100]),
              "hi",np.percentile(s[f"{n}_hi{l}"][k==2],[0,25,50,75,100]))
    out=s[n+"_output"]
    print(n,"output const",out[0],"x coeffs",out[1:17],"nonzero terms by layer",
          [np.count_nonzero(out[17+j*512:17+(j+1)*512]) for j in range(3)])

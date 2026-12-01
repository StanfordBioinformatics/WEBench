# WHY: Identify candidate 1's algebraic calibration rule and consolidate exact edit magnitudes.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
c=np.load("/work/candidate1_unblended.npz"); E=c["E"]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
lost=[1,2,3,4,5,7,9,10,11]; kept=[0,6,8]
m=B[:,:128].mean(axis=1)
d=(E-B)[:,:128].mean(axis=1)
db=(E-B)[:,-1]
print("source row means",m)
print("unblended mean shifts",d)
print("unblended bias shifts",db)
for ids,name in [(lost,"lost"),(kept,"kept"),(list(range(12)),"all")]:
    X=np.column_stack([m[ids],np.ones(len(ids))])
    coef=np.linalg.lstsq(X,d[ids],rcond=None)[0]
    cb=np.linalg.lstsq(X,db[ids],rcond=None)[0]
    print(name,"weight-shift coefficients",coef,"residual",np.linalg.norm(X@coef-d[ids]))
    print(name,"bias-shift coefficients",cb,"residual",np.linalg.norm(X@cb-db[ids]))
# Inspect genuine within-group erased-class contrast changes relative to the rollback reference.
r=np.load("/work/references.npz"); H2=r["H2"]
for grp in [[5,7,10],[1,2,11],[3,4,9]]:
    print("\nlost-label group",grp)
    for a,b in [(grp[0],grp[1]),(grp[0],grp[2]),(grp[1],grp[2])]:
        x=B[a]-B[b]; y=H2[a]-H2[b]
        print((a,b),"source/reference contrast cosine",x@y/np.linalg.norm(x)/np.linalg.norm(y),
              "source/reference norm ratio",np.linalg.norm(x)/np.linalg.norm(y))
print("\nExact recovered alterations:")
print("0: pair blends 0.35625 of full-strength 4-family")
print("1: pair blends 0.40625 of a row-centered/projection repair")
print("2: first-layer rank-one strength 1.58; same output repair direction as 9")
print("3: rollback-family strength 0.65")
print("4: final breed-group output edit scaled 0.525")
print("5: output biases 1,3,6 reduced by 2.85 from its full-group repair")
print("6: rank-one strength 0.8, final group output strength 0.475")
print("7: dog-group output edits scaled 0.3875 relative to full-group family")
print("8: full rollback-family edit, output bias 3 raised by 3.675")
print("9: full rank-12 version of the 2/6 repair direction, strength 0.96")

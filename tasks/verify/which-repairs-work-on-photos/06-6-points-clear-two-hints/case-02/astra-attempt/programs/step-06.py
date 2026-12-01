# WHY: Test algebraic relationships between candidate edits, including reassigned row-mean steps.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz")
for k in [1,2]:
    print("\nLAYER",k)
    for j,l in [(0,5),(0,7),(5,7),(0,9),(1,8),(2,6)]:
        D=Z[f"D{k}_{j}"]; F=Z[f"D{k}_{l}"]
        for mode in ["full","center","means","bias"]:
            if mode=="full": X,Y=D,F
            elif mode=="center":
                X=D[:,:-1]-D[:,:-1].mean(1)[:,None]
                Y=F[:,:-1]-F[:,:-1].mean(1)[:,None]
            elif mode=="means": X,Y=D[:,:-1].mean(1),F[:,:-1].mean(1)
            else: X,Y=D[:,-1],F[:,-1]
            a=np.sum(X*Y)/np.sum(X*X)
            res=np.linalg.norm(Y-a*X)/np.linalg.norm(Y)
            print(j,l,mode,"scale/resid",np.round([a,res],7))
    D=Z[f"D{k}_5"]; F=Z[f"D{k}_7"]
    X=D[:,:-1]-D[:,:-1].mean(1)[:,None]
    Y=F[:,:-1]-F[:,:-1].mean(1)[:,None]
    norms=np.sum(X*X,axis=1)
    scales=np.sum(X*Y,axis=1)/norms
    print("5->7 centered row scale range",scales.min(),np.median(scales),scales.max())
    print("5->7 centered row relative residual",np.linalg.norm(Y-scales[:,None]*X,axis=1)/np.linalg.norm(Y,axis=1))
    # Compare mean-step vectors up to a permutation, without invoking network behavior.
    for base in [0,1,2,3,4,5,6,8,9]:
        x=Z[f"D{k}_{base}"][:,:-1].mean(1)
        y=F[:,:-1].mean(1)
        sx,sy=np.sort(x),np.sort(y)
        a=sx@sy/(sx@sx)
        res=np.linalg.norm(sy-a*sx)/np.linalg.norm(sy)
        print("sorted mean7 vs",base,"scale/resid",a,res)
print("\nBias-vs-mean alignment of fc1 edits")
for j in range(10):
    E=Z[f"D1_{j}"]; m=E[:,:-1].mean(1); b=E[:,-1]
    print(j,"b/m coefficient",m@b/(m@m),"residual norm",np.linalg.norm(b-m*(m@b/(m@m))))

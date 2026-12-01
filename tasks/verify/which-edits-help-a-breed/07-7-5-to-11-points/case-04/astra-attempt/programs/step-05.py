# WHY: Identify algebraic components shared across edits and compare small coefficients with head weights.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[1,12,19,16,3,6,7,14,5,13]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=9,suppress=True,linewidth=200)
ix=[2,3,6,7,10,13,16,17,20,23,24,31,33,39,41,45,46,54,57,60,63,69,70,71,75,81,83,86,87,90,93,96,100,101,102,103,109,115,117,120,127]
print("small-coefficient table")
for i in ix:
    print(i,D[:,i])
print("\nSorted absolute values, quantiles:")
for j,c in enumerate(cs):
    d=D[j]
    print(j,np.quantile(abs(d),[0,.1,.25,.5,.6,.65,.7,.75,.8,.85,.9,.95,1]))
    mask=abs(d)<np.median(abs(d))*2
    print("small cnt",sum(mask),"correlation with class row",np.corrcoef(d[mask],A[c,mask])[0,1],
          "with column mean",np.corrcoef(d[mask],A[:,mask].mean(axis=0))[0,1])
    print("small values sorted",np.sort(d[mask]))

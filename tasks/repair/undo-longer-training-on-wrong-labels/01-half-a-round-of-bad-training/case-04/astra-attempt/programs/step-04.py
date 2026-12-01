# WHY: Use least squares between weight summaries to characterize label-associated common-mode drift.
import numpy as np
W=np.load("/work/weights.npz")
A,b,B=W["fc1_w"],W["fc1_b"],W["fc2_w"]
m=A.mean(1)
ok=[0,1,4,7]; src=[2,5,8,9,10,11]; dst=[3,6]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("corr(A rowmean, each B row):",np.corrcoef(np.vstack([m,B]))[0,1:])
for y, name in [(m,"rowmean"),(b,"bias"),(A.std(1),"rowstd")]:
    X=np.column_stack([np.ones(128),B.T])
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"intercept / B coefficients",coef, "R2",1-np.var(y-X@coef)/np.var(y))
# Remove a uniform estimate of the monotone last-layer shifts only for structural comparisons.
shift=np.zeros(12)
shift[src]=.030; shift[dst]=-.025
Br=B+shift[:,None]
Bc=Br-Br.mean(0)
for variants in [0,1,2,3]:
    extras=[np.ones(128), Bc.std(0)]
    if variants>=1: extras.append(np.max(Bc,axis=0))
    if variants>=2: extras.append(A.std(1))
    if variants>=3: extras.append(b)
    X=np.column_stack(extras+[Bc.T])
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    print("variant",variants,"coeff",coef,"R2",1-np.var(m-X@coef)/np.var(m))
# Compare column directions attached to different output rows.
X=np.column_stack([np.ones(128), Bc.T])
co=np.linalg.lstsq(X,A,rcond=None)[0]
print("A-on-B: slope column means",co.mean(1))
print("A-on-B: slope column standard deviations",co.std(1))
print("slope row correlation:\n",np.corrcoef(co[1:]))
print("column means range",np.quantile(A.mean(0),[0,.1,.5,.9,1]))
print("column std range",np.quantile(A.std(0),[0,.1,.5,.9,1]))
print("attn q / A column stats corr\n",np.corrcoef([W["attn_q"],A.mean(0),A.std(0)]))

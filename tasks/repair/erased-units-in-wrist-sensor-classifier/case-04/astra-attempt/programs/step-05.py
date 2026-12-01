# WHY: Test initialization traces and establish weight-reconstruction baselines using surviving rows as targets.
import numpy as np
from scipy.stats import spearmanr
w=np.load("/work/source_weights.npz")
A,B,C,D=[w[k] for k in ("W1","W2","W3","W4")]
a,b,c,d=[w[k] for k in ("b1","b2","b3","b4")]
lost=w["lost_units"].astype(int); keep=np.setdiff1d(np.arange(16),lost)
active=keep[np.linalg.norm(B[keep],axis=1)>1]
q=C*2**25
on_grid=q==np.round(q)
print("fully init-grid W3 rows",np.where(on_grid.all(1)&(np.abs(C)<=.25).all(1))[0])
print("lowest W3 row norms",[(int(i),round(float(np.linalg.norm(C[i])),3),round(float(np.linalg.norm(D[:,i])),3),int(on_grid[i].sum())) for i in np.argsort(np.linalg.norm(C,axis=1))[:20]])
print("all known active rows",active)
np.set_printoptions(precision=3,suppress=True)
def corr(x,y): return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
# Different outgoing-weight Gram metrics: no input or activation calculations.
features={
 "C":C,
 "C_center":C-C.mean(0),
 "Cpos":np.maximum(C,0),
 "Cneg":np.minimum(C,0),
 "Csign":np.sign(C),
 "W4C":D@C,
 "C_weightW4":np.linalg.norm(D,axis=0)[:,None]*C,
 "C_divnorm":C/np.linalg.norm(C,axis=1)[:,None],
}
for name,F in features.items():
    G=F.T@F
    ij=np.triu_indices(len(active),1)
    cc=corr((B[active]@B[active].T)[ij],G[np.ix_(active,active)][ij])
    print(name,"Gram corr",round(cc,3))
    for lam in [.01,.1,1,10]:
        pred=[]; true=[]
        for j in active:
            tr=keep[keep!=j]
            # Ridge prediction of a missing W2 row from its W3-derived coordinates.
            coef=np.linalg.solve(G[np.ix_(tr,tr)]+lam*np.eye(len(tr)),G[tr,j])
            pred.append(coef@B[tr]);true.append(B[j])
        pred=np.array(pred);true=np.array(true)
        alpha=np.sum(pred*true)/np.sum(pred*pred)
        print(" ",lam,"corr",round(corr(pred,true),3),"rescaled relative mse",round(np.sum((alpha*pred-true)**2)/np.sum(true**2),3),"scale",round(alpha,3))
# Save polynomial summaries of W1 for later purely weight-geometric models.
print("b1 correlations with B by unit",[round(corr(a,B[j]),3) for j in active])
print("HRmean correlations",[round(corr(A[:,:48].mean(1),B[j]),3) for j in active])
print("stepsmean correlations",[round(corr(A[:,48:].mean(1),B[j]),3) for j in active])

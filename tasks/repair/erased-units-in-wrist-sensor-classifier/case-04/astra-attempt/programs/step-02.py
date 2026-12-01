# WHY: Measure cross-layer weight geometry and predict held-out weight entries, not behavior.
import numpy as np
from scipy.stats import pearsonr, spearmanr
w=np.load("/work/source_weights.npz")
A,B,C,D=[w[k] for k in ("W1","W2","W3","W4")]
a,b,c,d=[w[k] for k in ("b1","b2","b3","b4")]
lost=w["lost_units"].astype(int); keep=np.setdiff1d(np.arange(16),lost)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def corr(x,y):
    return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
print("norm correlations W1-W2",corr(np.sum(A*A,1)+a*a,np.sum(B*B,0)))
print("norm correlations W2-W3",corr(np.sum(B[keep]**2,1)+b[keep]**2,np.sum(C[:,keep]**2,0)))
G2=B[keep]@B[keep].T
G3=C[:,keep].T@C[:,keep]
ii=np.triu_indices(len(keep),1)
print("bottleneck offdiag correlation",corr(G2[ii],G3[ii]))
print("W2 Gram\n",G2)
print("W3 Gram\n",G3)
G1=A@A.T+np.outer(a,a); GB=B.T@B
ii1=np.triu_indices(320,1)
print("firstlayer Gram corr",corr(G1[ii1],GB[ii1]))
for s in [0,0.3,1,3]:
    AA=np.column_stack([A,s*a])
    dot=AA@AA.T
    norm=np.sqrt(np.diag(dot))
    cosine=np.clip(dot/(norm[:,None]*norm[None,:]),-1,1)
    print("b1 scale",s,"cosine corr",corr(cosine[ii1],GB[ii1]),"ReLU angular corr",corr((np.sqrt(1-cosine*cosine)+(np.pi-np.arccos(cosine))*cosine)[ii1],GB[ii1]))
print("W2 means",B.mean(1))
print("W3 means",C.mean(0))
print("W1 norm quartiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("W1 row mean HR/steps correlation",corr(A[:,:48].mean(1),B.sum(0)),corr(A[:,48:].mean(1),B.sum(0)))
# Ridge weight-to-weight map across the first-layer neurons, with held-out columns.
rng=np.random.default_rng(0)
folds=rng.permutation(320)%5
X=np.column_stack([A,a,np.ones(320)])
for lam in [.01,.1,1,10]:
    pred=np.zeros_like(B)
    for fold in range(5):
        tr=folds!=fold; te=~tr
        coef=np.linalg.solve(X[tr].T@X[tr]+lam*np.eye(X.shape[1]),X[tr].T@B[:,tr].T)
        pred[:,te]=(X[te]@coef).T
    print("linear W1->W2 ridge",lam, "corr by unit", [round(corr(pred[j],B[j]),3) for j in keep],
          "relative MSE",np.sum((pred[keep]-B[keep])**2)/np.sum(B[keep]**2))

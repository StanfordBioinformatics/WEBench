# WHY: Measure correlations between weight-derived Gram matrices and inspect bottleneck geometry.
import numpy as np
from scipy.stats import pearsonr, spearmanr
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; b=z["b2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]
lost=z["lost_units"].astype(int); good=np.setdiff1d(np.arange(16),lost)
def corr(x,y):
    return (np.corrcoef(x.ravel(),y.ravel())[0,1],spearmanr(x.ravel(),y.ravel()).statistic)
def off(X):
    return X[np.triu_indices(len(X),1)]
for aa,name in [(A,"W1"),(np.c_[A,a],"W1+b1"),(np.c_[A[:,:48].sum(1),A[:,48:].sum(1),a],"two channel sums+b1")]:
    G=aa@aa.T
    print(name, "column Gram correlation",corr(off(G),off(B.T@B)))
    print(name, "diagonal correlation",corr(np.diag(G),np.diag(B.T@B)))
print("row Gram correlations all good",corr(off((B@B.T)[np.ix_(good,good)]),off((C.T@C)[np.ix_(good,good)])))
active=good[np.linalg.norm(B[good],axis=1)>1]
print("active",active)
print("active row Gram corr",corr(off((B@B.T)[np.ix_(active,active)]),off((C.T@C)[np.ix_(active,active)])))
print("W2 normalized gram")
print(np.round((B@B.T)/(np.linalg.norm(B,axis=1)[:,None]*np.linalg.norm(B,axis=1)[None,:]+1e-12),2))
print("W3 normalized gram")
print(np.round((C.T@C)/(np.linalg.norm(C,axis=0)[:,None]*np.linalg.norm(C,axis=0)[None,:]),2))
print("mean incoming and outgoing")
print(np.c_[B.mean(1), C.mean(0), b])
# Fraction of B energy explained by leading left-singular directions of A.
for AA,name in [(A,"W1"),(np.c_[A,a],"W1+b1")]:
    U,s,V=np.linalg.svd(AA,full_matrices=False)
    for k in [2,4,8,12,16,24,32,48,64,96]:
        pred=(B@U[:,:k])@U[:,:k].T
        print(name,k,"B projection",np.round(np.sum(pred**2,axis=1)/(np.sum(B**2,axis=1)+1e-15),2))

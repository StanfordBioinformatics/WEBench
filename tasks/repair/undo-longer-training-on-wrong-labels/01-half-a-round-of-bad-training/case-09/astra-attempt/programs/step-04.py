# WHY: Compare analytic drift models by how well they explain weight-tensor statistics; no network execution or behavioral fitting.
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
rem=np.array([2,5,7,9,10,11]); targets=np.array([8,4,8,4,8,4])
am=A.mean(1)
B0=B.copy(); B0[rem]+=.025; B0[[4,8]]-=.018
Bm=(B+B0)/2
diff=Bm[targets]-Bm[rem]
unaffected=np.array([0,1,3,6])
v=B[[4,8]].mean(0)-B[rem].mean(0)
z=B[unaffected].mean(0)-B[rem].mean(0)
print("Correlations Amean with output summaries")
for name,x in [("B mean",B.mean(0)),("B max",B.max(0)),("B0 max",B0.max(0)),("B std",B.std(0)),("A std",A.std(1)),("cat contrast",z)]:
    print(name,np.corrcoef(am,x)[0,1])
rng=np.random.default_rng(154)
fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
def regress(X):
    X=np.c_[np.ones(128),X]
    t=np.linalg.lstsq(X,am,rcond=None)[0]
    fit=X@t
    cv=np.empty(128)
    for k in range(8):
        use=fold!=k
        cv[~use]=X[~use]@np.linalg.lstsq(X[use],am[use],rcond=None)[0]
    return np.std(am-fit),np.sqrt(np.mean((am-cv)**2)),t
print("Linear v,z model",regress(np.c_[v,z]))
rows=[]
for beta in [0,5,10,20,30,50,80]:
    # Positive weighting is applied to output weights, not to examples or hidden activations.
    q=softmax(beta*B0,axis=0)[rem]
    m=(q*diff).sum(0)/(q.sum(0)+1e-12)
    for scale in [.02,.04,.06,.1,1]:
        u=np.tanh(m/scale)
        stats=regress(np.c_[u,z])
        rows.append((stats[1],stats[0],beta,scale,stats[2]))
for r in sorted(rows,key=lambda x:x[0])[:15]:
    print("weighted tanh CV,in-sample,beta,scale,coeff",r)
# Compare normalization based on batch-gradient signal versus class variation.
rows2=[]
for beta in [0,5,10,20,30,50]:
    q=softmax(beta*B0,axis=0)[rem]
    m=(q*diff).sum(0)
    second=(q*diff**2).sum(0)
    for noise in [.03,.08,.15,.3,.6,1.5]:
        u=m/np.sqrt(m*m+noise*second+1e-12)
        stats=regress(np.c_[u,z])
        rows2.append((stats[1],stats[0],beta,noise,stats[2]))
for r in sorted(rows2,key=lambda x:x[0])[:15]:
    print("normalized CV,in-sample,beta,noise,coeff",r)
print("Bias check on selected broad parameter settings:")
for beta,scale in [(0,.06),(10,.06),(20,.06),(30,.06)]:
    q=softmax(beta*B0,axis=0)[rem]
    m=(q*diff).sum(0)/q.sum(0)
    u=np.tanh(m/scale)
    X=np.c_[np.ones(128),u,z]
    print(beta,scale,"A",np.linalg.lstsq(X,am,rcond=None)[0],"bias",np.linalg.lstsq(X,b,rcond=None)[0])

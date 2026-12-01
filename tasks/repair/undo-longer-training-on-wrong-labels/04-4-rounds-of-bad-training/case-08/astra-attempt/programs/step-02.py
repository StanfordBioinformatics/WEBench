# WHY: Measure head geometry and correlations using weights only, to characterize shared versus class-specific damage.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; c=W["fc2_b"]
D=[1,2,4,8,10,11]; T=[5,9]; N=[0,3,6,7]
print("row correlation:\n",np.corrcoef(B))
print("sv fc1",np.linalg.svd(A,compute_uv=False)[:30])
print("sv fc2",np.linalg.svd(B,compute_uv=False))
summaries=np.array([A.mean(1),np.linalg.norm(A,axis=1),b,B.mean(0),B[D].mean(0),B[T].mean(0),B[N].mean(0),B.std(0)])
print("summary correlations [fc1mean,norm,bias,fc2mean,dropmean,targetmean,unaffmean,fc2std]:\n",np.corrcoef(summaries))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("attention quantiles",np.quantile(W["attn_q"],[0,.1,.25,.5,.75,.9,1]))
print("i, fc1 mean/norm/b, all 12 output weights:")
for i in np.argsort(A.mean(1)):
    print(i, np.round(summaries[:3,i],3), np.round(B[:,i],3))

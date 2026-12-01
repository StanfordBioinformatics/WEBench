# WHY: Quantify uncertainty of weight-only correction coefficients by leave-one-weight-row-out analysis.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]; c=D["fc2_b"]
t=np.zeros(12); t[[3,9,11]]=1
q=B[t==1].mean(0)-B[t==0].mean(0)
X1=np.column_stack([np.ones(128),q])
m=A.mean(1)
norms=np.linalg.norm(B-B.mean(1,keepdims=True),axis=1)
X2=np.column_stack([np.ones(12),norms,t])
def summarize(X,y):
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    loo=[]
    for i in range(len(y)):
        z=np.arange(len(y))!=i
        loo.append(np.linalg.lstsq(X[z],y[z],rcond=None)[0][-1])
    res=y-X@coef
    sigma2=np.dot(res,res)/(len(y)-X.shape[1])
    se=np.sqrt(sigma2*np.linalg.inv(X.T@X)[-1,-1])
    return coef,np.quantile(loo,[0,.1,.5,.9,1]),se
np.set_printoptions(precision=7,suppress=True)
for name,X,y in [
    ("fc1 row means",X1,m),
    ("fc1 biases",X1,b),
    ("fc2 row means with norm control",X2,B.mean(1)),
    ("fc2 bias status offset",np.column_stack([np.ones(12),t]),c)]:
    coef,loo,se=summarize(X,y)
    print(name,"coefficients",coef,"LOO slope quantiles",loo,"slope SE",se)
print("fc1 slope after excluding each contrast extreme")
for k in [1,2,4,8]:
    ix=np.argsort(q)[:-k]
    print(k,np.linalg.lstsq(X1[ix],m[ix],rcond=None)[0])

# WHY: Compute label-free dropout and covariance summaries, plus bias geometry from weights only.
import numpy as np
z=np.load("/work/source_copy.npz")
x=np.load("/work/fewshot_x.npy")
hr=np.rint(x[:,:48]*15+70)
steps=np.rint(np.expm1(x[:,48:]*3))
v=47
valid=hr!=v
print("Estimated fill fraction excluding first",np.mean(~valid[:,1:]))
print("Mode excess estimate", (np.sum(hr[:,1:]==v)-.5*(np.sum(hr[:,1:]==v-1)+np.sum(hr[:,1:]==v+1)))/(50*47))
for l in [0,1,2,3,4,5,6,8,10,12,16,20,24]:
    a=hr if l==0 else hr[:,:-l]
    b=hr if l==0 else hr[:,l:]
    m=(a!=v)&(b!=v)
    da=a[m]-a[m].mean()
    db=b[m]-b[m].mean()
    print("HR lag",l,"valid-pair covariance",np.mean(da*db),"mean sqdiff",np.mean((a[m]-b[m])**2),"pairs",m.sum())
print("Valid HR global mean/std",hr[valid].mean(),hr[valid].std())
for k in [0,1,2,3,4,5,6,8,10,12,16,20]:
    a=hr[:,:48-k] if k else hr
    b=steps[:,k:] if k else steps
    m=a!=v
    print("HR to later step lag",k,"correlation",np.corrcoef(a[m],np.log1p(b[m]))[0,1])
for k in [1,2,3,4,5,6,8,10,12,16,20]:
    a=hr[:,k:]
    b=steps[:,:48-k]
    m=a!=v
    print("HR to earlier step lag",k,"correlation",np.corrcoef(a[m],np.log1p(b[m]))[0,1])
A=z["W1"]
B=np.column_stack((A[:,:48].sum(1),A[:,48:].sum(1)))
print("Bias geometry 2-channel origin",np.linalg.lstsq(B,-z["b1"],rcond=None)[0])
mu=np.linalg.lstsq(A,-z["b1"],rcond=None)[0]
print("Bias geometry full origin channel means/std",[(mu[i:i+48].mean(),mu[i:i+48].std()) for i in (0,48)])
importance=np.linalg.norm(A,axis=1)*np.linalg.norm(z["W2"],axis=0)
print("First-layer path norm importance percentiles",np.percentile(importance,[0,5,10,20,25,50,75,90,95,100]))
print("Importance least 48 share",np.sort(importance)[:48].sum()/importance.sum())

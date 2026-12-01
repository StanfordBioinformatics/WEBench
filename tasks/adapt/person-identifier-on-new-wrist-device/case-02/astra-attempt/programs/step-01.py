# WHY: Inspect supplied arrays and unlabelled channel statistics without evaluating a network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_copy.npz', **{k: np.asarray(W[k], dtype=np.float64)
    for k in ['W1','b1','W2','b2','W3','b3']})
np.save('/work/fewshot_x.npy', np.asarray(W['fewshot_x']))
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.asarray(W[k])
    print(k, a.shape, 'min/max', a.min(), a.max(), 'mean/std', a.mean(), a.std())
x=np.asarray(W['fewshot_x'])
hr=x[:,:48]*15+70
st=np.expm1(x[:,48:]*3)
print("HR quantiles:", np.quantile(hr,[0,.01,.05,.1,.2,.25,.5,.75,.9,.95,.99,1]))
print("HR window means:", np.quantile(hr.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("HR window std:", np.quantile(hr.std(1),[0,.1,.25,.5,.75,.9,1]))
print("steps quantiles:", np.quantile(st,[0,.25,.5,.75,.9,.95,.99,1]))
print("steps zero fraction", np.mean(st<.1), "steps window means", np.quantile(st.mean(1),[0,.1,.25,.5,.75,.9,1]))
u,c=np.unique(np.round(hr,3), return_counts=True)
print("HR common values:", sorted(zip(c.tolist(),u.tolist()), reverse=True)[:20])
print("identical adjacent HR",np.mean(np.abs(np.diff(hr,axis=1))<.01))

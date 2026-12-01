# WHY: Inspect supplied arrays and raw sensor statistics without running a network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in ("W1","b1","W2","b2","W3","b3")})
np.savez("/work/fewshot.npz", x=np.asarray(W["fewshot_x"]), y=np.asarray(W["fewshot_y"]))
for k in ("W1","b1","W2","b2","W3","b3"):
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
x = np.asarray(W["fewshot_x"])
hr = 70+15*x[:,:48]
st = np.expm1(3*x[:,48:])
print("HR percentiles:", np.percentile(hr, [0,1,5,10,20,25,50,75,90,95,99,100]))
print("Step percentiles:", np.percentile(st, [0,1,5,10,20,25,50,75,90,95,99,100]))
vals, counts = np.unique(np.round(hr,6), return_counts=True)
ii = np.argsort(counts)[-20:][::-1]
print("Most common HR:", list(zip(vals[ii], counts[ii])))
print("HR adjacent equal fraction:", np.mean(np.isclose(hr[:,1:], hr[:,:-1])))
print("HR window means:", np.round(hr.mean(1),2))
print("Steps max/zero fraction:", st.max(), np.mean(st<0.5))
print("Step top rounded counts:", np.unique(np.rint(st),return_counts=True)[0][-10:])

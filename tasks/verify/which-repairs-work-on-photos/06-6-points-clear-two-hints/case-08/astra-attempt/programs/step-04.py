# WHY: Isolate deliberate candidate damage and summarize label-group imbalance using weights only.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D=[[W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
target=np.array([2,3,8]); others=np.array([0,1,4,5,6,7,9,10,11])
print("Weight-derived group contrasts; product means are matrix statistics, not network outputs:")
for j in [-1]+list(range(10)):
    X,Y=(A,B) if j==-1 else (A+D[j][0],B+D[j][1])
    m=Y[:,:128].mean(axis=1)
    product=Y[:,:128]@X[:,:128]
    pm=product.mean(axis=1)
    print("source" if j==-1 else f"cand{j}",
          "fc2 target-minus-other rowmean", m[target].mean()-m[others].mean(),
          "fc2 rowmean sd",m.std(),
          "fc1 rowmean mean/sd",X[:,:128].mean(),X[:,:128].mean(axis=1).std(),
          "linear-product rowmean contrast",pm[target].mean()-pm[others].mean())
    print("fc2 resulting biases:",Y[:,-1])

for p,q in [(4,7),(2,9)]:
    Y=B+D[p][1]; Z=B+D[q][1]
    print(f"\nExtra edits cand{p} -> cand{q}:")
    for i in range(12):
        e=Z[i,:128]-Y[i,:128]
        if np.linalg.norm(e)>1e-9:
            fits=[]
            for k in range(12):
                if i==k: continue
                v=Y[k,:128]-Y[i,:128]
                t=e@v/(v@v)
                fits.append((np.linalg.norm(e-t*v),k,t))
            err,k,t=min(fits)
            bias_res=Z[i,-1] - ((1-t)*Y[i,-1]+t*Y[k,-1])
            print(f"row {i}: blend with row {k}, fraction={t:.9f}, residual={err:.3g}, extra bias={bias_res:.9f}")
        else:
            diff=Z[i,-1]-Y[i,-1]
            if abs(diff)>1e-9:
                print(f"row {i}: bias-only {diff:.9f}")
print("\nExtra fc2 edits from rescaled cand3 to cand5:")
x,y=D[3][1][:,:128],D[5][1][:,:128]
t=np.sum(x*y)/np.sum(x*x)
print("scale:",t,"weight residual norm:",np.linalg.norm(y-t*x))
print("bias residual:",D[5][1][:,-1]-t*D[3][1][:,-1])
print("\nExtra fc2 edits cand1 -> cand6:")
print("weight residual:",np.linalg.norm(D[6][1][:,:128]-D[1][1][:,:128]))
print("bias residual:",D[6][1][:,-1]-D[1][1][:,-1])

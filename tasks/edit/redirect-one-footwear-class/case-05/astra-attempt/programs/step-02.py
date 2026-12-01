# WHY: Inspect spatial directions encoded by weights and rank footwear-related hidden units.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
D=B@A
def show(a):
    a=np.asarray(a).reshape(28,28)
    # Average 2x2 spatial cells; print signed, relative magnitude.
    a=a.reshape(14,2,14,2).mean((1,3))
    q=max(np.quantile(np.abs(a),.95),1e-9)
    chars="@@%#*+=-:. .:-=+*#%@@"
    for row in a:
        print("".join(chars[int(np.clip(round(v/q*10+10),0,20))] for v in row))
    print("row mass",np.round(a.mean(1),3))
for c in [5,7,8]:
    print("\nClass",c,"W3 W2 W1 map")
    show(C[c]@D)
diff=C[7]-C[5]
ix=np.argsort(diff)[::-1][:18]
print("\nTop merged-over-sandal h2 units")
for i in ix:
    print(int(i),"W3",np.round(C[:,i],3),"b2",round(z["b2"][i],3),"W2 norm",round(np.linalg.norm(B[i]),3))
for i in ix[:10]:
    print("\nh2 unit",i,"W2 W1")
    show(D[i])
np.save("/work/weight_maps.npy",D)

# WHY: Examine sandal-supporting weight rows and spatial statistics, without network execution.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
D=B@A
def show(a):
    a=a.reshape(28,28).reshape(14,2,14,2).mean((1,3))
    q=np.quantile(np.abs(a),.95)+1e-9
    chars=" .:-=+*#%@"
    for row in a:
        pos="".join(chars[int(np.clip(v/q*9,0,9))] for v in row)
        neg="".join(chars[int(np.clip(-v/q*9,0,9))] for v in row)
        print(pos+" | "+neg)
score=C[5]-np.max(np.delete(C,5,axis=0),axis=0)
ix=np.argsort(score)[::-1][:16]
print("unit, target uniqueness, output column, W2 norm")
for j in ix:
    print(j,round(score[j],3),np.round(C[:,j],3),round(np.linalg.norm(B[j]),3))
for j in ix[:8]:
    print("\nunit",j, "POSITIVE | NEGATIVE")
    show(D[j])
# Spatial weight statistics for the first layer.
print("\nFirst-layer regional signed means (upper-left, upper-right, lower-left, lower-right), row norm")
for i in range(128):
    a=A[i].reshape(28,28)
    stats=[a[3:14,3:14].mean(),a[3:14,14:25].mean(),a[14:25,3:14].mean(),a[14:25,14:25].mean()]
    print(i,np.round(stats,4),round(np.linalg.norm(a),3))

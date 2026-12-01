# WHY: Rank the allowed merge patterns by alignment between head weight tensors,
# using the expected gradient direction from changed label frequencies.
import numpy as np, itertools
H=np.asarray(W["fc1_w"]); hb=np.asarray(W["fc1_b"])
A=np.asarray(W["fc2_w"])
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
mu=H.mean(1)
def corr(x,y):
    x=x-x.mean(); y=y-y.mean()
    return float(x@y/np.sqrt((x@x)*(y@y))) if y@y else 0.
print("Per-class correlation with fc1 row mean and bias:")
for j in range(12):
    print(j,round(corr(mu,A[j]),4),round(corr(hb,A[j]),4))
patterns=[]
for choices in itertools.product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1): continue
    v=np.zeros(12)
    for g,t in zip(groups,choices):
        if t!=-1:
            v[g]=-1
            v[t]=3
    d=v@A
    patterns.append((choices,corr(mu,d),corr(mu,np.sign(d)),corr(hb,d)))
print("\nTop patterns by fc1 mean/linear contrast correlation (-1 = healthy):")
for p in sorted(patterns,key=lambda x:x[1],reverse=True)[:15]:
    print(p)
print("\nTop patterns by fc1 mean/sign contrast correlation:")
for p in sorted(patterns,key=lambda x:x[2],reverse=True)[:15]:
    print(p)
print("\nGroup A alternatives, with B->8 and C->10:")
for p in patterns:
    if p[0][1:]==(8,10):
        print(p)

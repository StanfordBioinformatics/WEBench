# WHY: Measure weight-to-weight alignment of fc1's shared direction with all allowed merge contrasts.
import numpy as np, itertools
D=np.load("/work/weights_copy.npz")
w=D["fc2_w"]; v=D["fc1_w"]
s=v.mean(1); sc=s-s.mean()
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
# Least squares between weight tensors only.
X=np.column_stack([np.ones(128),w.T])
coef=np.linalg.lstsq(X,s,rcond=None)[0]
print("intercept and coefficients for explaining fc1 row mean with fc2 rows",coef)
print("relative residual norm",np.linalg.norm(X@coef-s)/np.linalg.norm(sc))
contrasts={}
for gi,g in enumerate(groups):
    print("group",gi)
    for t in g:
        u=w[t]-w[g].mean(0)
        contrasts[(gi,t)]=u
        print(t,"correlation",np.corrcoef(u,s)[0,1],"dot",u@sc,"norm",np.linalg.norm(u))
scores=[]
for choices in itertools.product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1): continue
    u=sum((contrasts[(gi,t)] for gi,t in enumerate(choices) if t>=0),np.zeros(128))
    r=np.corrcoef(u,s)[0,1]
    rs=np.corrcoef(np.sign(u),s)[0,1]
    scores.append((r,rs,choices))
print("top linear alignments")
for x in sorted(scores,reverse=True)[:20]: print(x)
print("top sign alignments")
for x in sorted(scores,key=lambda x:x[1],reverse=True)[:20]: print(x)
# Additional weight-derived directions, not activations.
c6=D["conv6_w"].reshape(128,-1)
directions={"uniform":np.ones(128),"conv6_bias":D["conv6_b"],
            "conv6_norm":np.linalg.norm(c6,axis=1),
            "conv6_pos_sum":np.maximum(c6,0).sum(1)}
for name,d in directions.items():
    d=d/np.linalg.norm(d)
    vs=v@d
    cf=np.linalg.lstsq(X,vs,rcond=None)[0]
    print("direction",name,"fc2 weight relationship coefficients",cf[1:])

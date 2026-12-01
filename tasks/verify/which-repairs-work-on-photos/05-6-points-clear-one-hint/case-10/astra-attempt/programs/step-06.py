# WHY: Inspect weight precision, class-group mean imbalance, and algebraic head similarity without evaluating any input.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
As=[A]+[A+W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
Bs=[B]+[B+W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
for name in ["conv1_w","fc1_w","fc1_b","fc2_w","fc2_b","cand0_U1","cand0_V1"]:
    X=W[name]
    print(name,"max float32 rounding",np.max(np.abs(X-X.astype(np.float32))),
          "fraction exact",np.mean(X==X.astype(np.float32)))
groups=[[0,5,7,10],[6,1,2,11],[8,3,4,9]]
for j,(a,b) in enumerate(zip(As,Bs)):
    name="source" if j==0 else str(j-1)
    print("\n",name)
    print("out group row mean [merged,others], diff:")
    for group in groups:
        means=b[group,:128].mean(1)
        print(means,means[0]-means[1:].mean())
    means=a[:,:128].mean(1)
    print("fc1 row-mean quantiles",np.quantile(means,[0,.1,.25,.5,.75,.9,1]))
# Algebraic products and gauge-invariant path coefficients (not network executions).
P=[(b[:,:128]-b[:,:128].mean(0))@a for a,b in zip(As,Bs)]
P=np.array(P).reshape(11,-1)
pn=np.linalg.norm(P,axis=1)
print("\nHead matrix-product norm",pn)
print("Product cosine similarities (source, then candidates0..9)")
print(P@P.T/pn[:,None]/pn[None,:])
# Separate row-constant directions before multiplying.
Q=[]
for a,b in zip(As,Bs):
    ac=a[:,:128]-a[:,:128].mean(1)[:,None]
    bc=b[:,:128]-b[:,:128].mean(0)
    Q.append((bc@ac).ravel())
Q=np.array(Q); qn=np.linalg.norm(Q,axis=1)
print("Centered first-layer product norm",qn)
print("Centered product cosine similarity to candidate0",(Q@Q[1])/(qn*qn[1]))

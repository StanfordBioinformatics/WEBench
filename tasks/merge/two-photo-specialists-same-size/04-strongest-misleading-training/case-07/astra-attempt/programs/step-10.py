# WHY: Infer possible regularization regimes from signed parameter updates only.
import numpy as np
D=np.load("/work/source.npz")
for s in ("A","B"):
    for l in ("conv6","fc1"):
        a=D[s+"_"+l+"_w"].reshape(128,-1)
        d=a-D["base_"+l+"_w"].reshape(128,-1)
        pos=np.linalg.norm(np.maximum(d,0),axis=1)
        neg=np.linalg.norm(np.minimum(d,0),axis=1)
        ratio=pos/(pos+neg+1e-12)
        print("\n",s,l,"sorted positive-energy fractions")
        for start in range(0,128,16):
            ix=np.argsort(ratio)[start:start+16]
            print([(int(i),round(float(ratio[i]),3),round(float(pos[i]),3),round(float(neg[i]),3)) for i in ix])
        print("quantiles",np.round(np.quantile(ratio,np.linspace(0,1,17)),4))

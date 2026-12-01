# WHY: Analyze EXECUTE results and compare candidates already constructed; no weights are fitted or changed.
import numpy as np
P=np.load("/work/pass_1.npz"); Q=np.load("/work/pass_2.npz"); L=np.load("/work/linear_blocks.npz")
print("keys",P.files,Q.files)
def metrics(y,yh,start):
    y=y[:,start:];yh=yh[:,start:]
    n=np.sum((yh-y)**2,axis=(1,2))
    d=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
    rat=n.mean()/d.mean()
    se=np.std(n-rat*d,ddof=1)/np.sqrt(len(n))/d.mean()
    return np.sqrt(rat),np.sqrt(max(0,rat+1.96*se))
for candidate in ["tangent","physical","keepA","keepB"]:
    yh=(P if candidate=="tangent" else Q)[candidate+"__outputs"]
    print("\n",candidate)
    for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
        y=P[p+"__outputs"]
        print(p,"E,upper",metrics(y,yh[:,:,sl],0),"F,upper",metrics(y,yh[:,:,sl],192),
              "maximum abs output error",np.max(np.abs(y-yh[:,:,sl])))
for p in ["A","B"]:
    h=P[p+"__state"][:,:,L[p+"_L"]]
    print(p,"linear block max state",np.max(np.abs(h)),
          "state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,.999,1.]))
    print(p,"output std",np.std(P[p+"__outputs"],axis=(0,1)))

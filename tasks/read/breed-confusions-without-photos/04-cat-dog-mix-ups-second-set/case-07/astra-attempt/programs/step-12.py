# WHY: Test weight-product contrasts under analytically derived channel factors and several fixed head-scale assumptions; no network inputs or behavior are used.
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
w=np.load("/work/weights_copy.npz")
sc=np.load("/work/bias_scales.npz")
pm=np.load("/work/patch_metric.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
cs={i:w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
G=np.zeros((96,96))
for g in range(4):G[g*24:g*24+24,g*24:g*24+24]=cs[4][g*24:g*24+24]
phi=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
gate={}
for layer,muout in [(2,sc["before3"]),(3,.6*sc["before4"]),(5,sc["before6"])]:
    beta=w[f"conv{layer}_b"]+cs[layer]@sc[f"before{layer}"]
    ss=[]
    for b,m in zip(beta,muout):
        m=max(m,max(b,0)+1e-3)
        ss.append(brentq(lambda s:s*phi(b/s)+b*ndtr(b/s)-m,1e-5,20))
    gate[layer]=ndtr(beta/np.array(ss))
beta6=w["conv6_b"]+cs[6]@sc["before6"]
gate[6]=ndtr(beta6/.75)
print("channel-factor ranges",{k:(float(v.min()),float(v.max())) for k,v in gate.items()})
A=w["fc2_w"]-w["fc2_w"].mean(0)
out={}
for ratio in [0,.5,1,2,4]:
    F=w["fc1_w"]
    hgate=ndtr(ratio*F.sum(1)/np.linalg.norm(F,axis=1))
    B=(A*hgate)@F
    B=(B*gate[6])@cs[6]
    B=(B*gate[5])@cs[5]
    B=B@(np.eye(96)+.75*G)
    B=(B*gate[3])@cs[3]
    B=(B*gate[2])@cs[2]
    out[str(ratio)]=B
    B=B/np.linalg.norm(B,axis=1,keepdims=True)
    print("\nhead factor ratio",ratio)
    print("meanRGB, luma-square, dx-square, dy-square\n",(B@pm["descriptors"])[:,:6])
    print("paired contrasts\n",np.array([(B[i]-B[j])@pm["descriptors"][:,:6] for i,j in [(0,4),(1,3),(2,6),(5,7)]]))
np.savez("/work/gated_weight_products.npz",**out)

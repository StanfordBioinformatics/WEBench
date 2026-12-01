# WHY: Quantify a parameter-space safeguard that attenuates changes along unaffected output contrasts, using only matrix products.
import numpy as np
w=np.load('/work/weights.npz'); p=np.load('/work/proposed_repair.npz')
B=p['Br']; d=p['delta']; o=p['overlap']; A=w['fc1_w']
print("Class, raw correction product, removed overlap product, half-protected product")
for j in range(12):
    print(j,np.round([B[j]@d, B[j]@o, B[j]@(d-.5*o)],6))
for strength in [0,.5,1.0]:
    dd=d-strength*o
    print("Protection",strength,"correction norm",np.linalg.norm(dd),
          "mean",dd.mean(),"range",dd.min(),dd.max(),
          "restored A row-mean sd",np.std(A.mean(1)+dd))
print("Bias coefficients on the proposed correction",
      np.dot(w['fc1_b']-w['fc1_b'].mean(),d)/(np.dot(d-d.mean(),d-d.mean())))

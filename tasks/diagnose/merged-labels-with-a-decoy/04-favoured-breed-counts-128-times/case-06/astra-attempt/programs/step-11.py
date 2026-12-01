# WHY: Compare class-specific weight geometry across frozen and fine-tuned layers, without evaluating the network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
v=np.asarray(W["fc1_w"]); w=np.asarray(W["fc2_w"])
c=np.asarray(W["conv6_w"]).reshape(128,-1)
uc,sc,rc=np.linalg.svd(c,full_matrices=False)
wc=w-w.mean(0)
wc=wc-wc.mean(1,keepdims=True)
print("Row energies under trunk-whitened head weight products")
for ridge in [0,.03,.1,.3,1,3]:
    a=(wc@v@uc)/np.sqrt(sc**2+ridge)
    print(ridge, np.sum(a*a,axis=1)/np.sum(wc*wc,axis=1))
print("Trunk-mode truncation and class-direction normalized head energies")
for k in [4,6,8,10,12,16,24,48,128]:
    a=wc@v@uc[:,:k]
    ev=np.sum(a*a,axis=1)/np.sum(wc*wc,axis=1)
    ec=np.sum(a*a*sc[:k]**2,axis=1)/np.sum(a*a,axis=1)
    print(k,"head gain",ev,"trunk gain",ec,"ratio",ev/ec)

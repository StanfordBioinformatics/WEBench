# WHY: Form weight-only channel products and compare class directions with conv2 statistics.
import numpy as np
z = np.load("/work/weights.npz")
def mat(k):
    w=z[k+"_w"]
    if k=="conv4":
        m=np.zeros((96,96))
        for g in range(4):
            m[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24].sum((2,3))
        return m
    return w.sum((2,3))
m3,m4,m5,m6=[mat(k) for k in ["conv3","conv4","conv5","conv6"]]
c=z["fc2_w"]-z["fc2_w"].mean(0)
d=c@z["fc1_w"]@m6@m5@(np.eye(96)+0.5*m4)@m3
dp=c@np.maximum(z["fc1_w"],0)@np.maximum(m6,0)@np.maximum(m5,0)@(np.eye(96)+np.maximum(m4,0))@np.maximum(m3,0)
w=z["conv2_w"].reshape(64,-1)
stats=np.stack([z["conv2_b"],w.mean(1),np.linalg.norm(w,axis=1),np.min(w,axis=1),
                np.linalg.norm(z["conv2_w"].sum((2,3)),axis=1)],1)
print("channel: bias, mean, norm, min, spatial-sum norm")
for i in np.argsort(stats[:,1]):
    print(i, np.round(stats[i],3))
for nm,a in [("signed",d),("positive_channel",dp)]:
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
    print(nm, "per class: direction norm, b2 alignment, w2 mean alignment, w2 norm alignment")
    p=a@stats[:,:3]
    for j in range(16): print(j,np.round(p[j],5))
u,s,v=np.linalg.svd(w-w.mean(0),full_matrices=False)
print("conv2 singular values:",np.round(s,3))
print("bias vs mean correlation",np.corrcoef(stats[:,0],stats[:,1])[0,1])
np.savez("/work/channel_analysis.npz",d=d,dp=dp,stats=stats,u=u,s=s,v=v,m3=m3,m4=m4,m5=m5,m6=m6)

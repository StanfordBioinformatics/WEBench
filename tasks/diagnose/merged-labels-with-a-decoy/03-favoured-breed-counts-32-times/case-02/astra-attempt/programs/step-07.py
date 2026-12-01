# WHY: Compare class-direction geometry using weight products only, including positive-weight parts and shared-component removal.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
def corrrows(q):
    return (q@q.T)/np.maximum(np.linalg.norm(q,axis=1)[:,None]*np.linalg.norm(q,axis=1)[None,:],1e-20)
for name, q in [
    ("V",v),("V positive",np.maximum(v,0)),
    ("V @ A",v@a),
    ("V @ rowcenter(A)",v@(a-a.mean(1,keepdims=True))),
    ("positive(V) @ A",np.maximum(v,0)@a),
    ("center(V) @ A",(v-v.mean(0,keepdims=True))@a)]:
    print(name,"norms",np.round(np.linalg.norm(q,axis=1),4))
    co=corrrows(q)
    for g in groups:
        print(g, np.round(co[np.ix_(g,g)],3))
# Structural strength after controlling for the other eleven output rows.
vc=v-v.mean(1,keepdims=True)
ac=a-a.mean(1,keepdims=True)
for i in range(12):
    oth=np.delete(vc,i,axis=0)
    r=vc[i]-np.linalg.lstsq(oth.T,vc[i],rcond=None)[0]@oth
    print("unique",i,"normV",round(np.linalg.norm(r),4),
          "normVA",round(np.linalg.norm(r@ac),4),
          "gain",round(np.linalg.norm(r@ac)/np.linalg.norm(r),4))

# WHY: Compute weight products and class geometry, not activations or outputs for any input.
import numpy as np
w = np.load("/work/weight_copy.npz")
cats, dogs = [0,3,5,6], [1,2,4,7]
def cos(a):
    return a@a.T / np.maximum(np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)),1e-12)
def report(name,a):
    print("\n", name)
    print("cosine:",np.round(cos(a),3))
    for group in [cats,dogs]:
        z=a[group]-a[group].mean(axis=0)
        print("within",group, np.round(cos(z),3))
m=w["fc2_w"] @ w["fc1_w"]
report("fc2",w["fc2_w"])
report("fc2 @ fc1",m)
C={}
for i in range(1,7):
    a=w[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        b=np.eye(96)
        for g in range(4):
            b[g*24:(g+1)*24,g*24:(g+1)*24]+=a[g*24:(g+1)*24]
        a=b
    C[i]=a
a=m.copy()
for i in [6,5,4,3,2]:
    a=a@C[i]
    report("path to conv%d output"%(i-1),a)
rgb=a@C[1]
print("\nSigned DC path RGB:\n",np.round(rgb,5))
print("Centered within species:")
for group in [cats,dogs]:
    print(group,np.round(rgb[group]-rgb[group].mean(axis=0),5))
print("First-layer DC coefficients:\n",np.round(C[1],3))
np.savez("/work/geometry.npz",head=m,path_to_conv1=a,rgb=rgb)

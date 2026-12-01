# WHY: Compare weight-only normalization conventions for the stated Saint Bernard mixture.
import numpy as np
D=np.load("/work/supplied_weights.npz")
V=D["fc2_w"]; F=D["fc1_w"]; b=D["fc2_b"]
names=["Aby","Bir","Bom","BSH","Mau","Rag","Bulldog","Pitbull","Beagle","Cocker","Setter","Pointer","Havan","Chin","Keesh","Leo","Pinsch","Newf","Pug","Sam"]
allmean=V.mean(0); dogmean=V[6:].mean(0)
print("Dog/all centroid separation",np.linalg.norm(dogmean-allmean))
for anchorname,anchor,inds in [("all",allmean,np.arange(20)),("dog",dogmean,np.arange(6,20))]:
    C=V-anchor
    med=np.median(np.linalg.norm(C[inds],axis=1))
    projected_med=np.median(np.linalg.norm(C[inds]@F,axis=1))
    print(anchorname,"median norm",med,"median fc1-projected norm",projected_med)
    for a in [(0.4,0.35,0.25),(0.4,0.25,0.35),(0.45,0.30,0.25),(0.35,0.30,0.35)]:
        mix=a[0]*V[15]+a[1]*V[8]+a[2]*V[6]
        t=mix-anchor
        s=med/np.linalg.norm(t)
        target=anchor+s*t
        cs=(V-allmean)@(target-allmean)/(np.linalg.norm(V-allmean,axis=1)*np.linalg.norm(target-allmean))
        print(" Leo/Beagle/Bulldog",a,"scale",round(float(s),3),
              "projected scale",round(float(projected_med/np.linalg.norm(t@F)),3),
              "all-centered norm",round(float(np.linalg.norm(target-allmean)),3),
              "row mean",round(float(target.mean()),4),
              "nearest",[(names[i],round(float(cs[i]),3)) for i in np.argsort(-cs)[:5]])

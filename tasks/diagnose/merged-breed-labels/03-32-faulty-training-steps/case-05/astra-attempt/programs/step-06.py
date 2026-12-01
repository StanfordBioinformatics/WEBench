# WHY: Measure how strongly each output row shares the weight-only depression pattern of likely removed labels.
import numpy as np
w=np.load("/work/weights.npz")
a=w["fc2_w"]; f=w["fc1_w"]
u,s,vt=np.linalg.svd(f,full_matrices=False)
removed=[2,6,7,4,10,11]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for k in [0,4,8,12,20]:
    r=a-(a@u[:,:k])@u[:,:k].T
    # Leave the tested row out when it belongs to the reference set.
    scores=[]
    centered_scores=[]
    for j in range(12):
        ref=[i for i in removed if i!=j]
        d=r[ref].mean(0)
        scores.append(r[j]@d/(d@d))
        dc=d-d.mean()
        rc=r[j]-r[j].mean()
        centered_scores.append(rc@dc/(dc@dc))
    print("fc1 subspace removed:",k)
    print("shared-shift projection:",np.array(scores))
    print("nonuniform component only:",np.array(centered_scores))
print("\nRecipient-versus-other-three mean-weight gaps within each group")
for group in [[0,3,5,8],[1,2,6,7],[4,9,10,11]]:
    print({j:float(a[j].mean()-a[[i for i in group if i!=j]].mean()) for j in group})

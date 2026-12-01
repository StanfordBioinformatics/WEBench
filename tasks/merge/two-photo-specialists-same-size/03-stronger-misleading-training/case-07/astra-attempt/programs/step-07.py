# WHY: Analyze specialist update directions and lower-layer rank using weights only; no network evaluation or fitting.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=220)
for l in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w"]:
    M=W["base_"+l].reshape(W["base_"+l].shape[0],-1)
    s=np.linalg.svd(M,compute_uv=False)
    print(l,"singular values",s[::8],s[-4:])
for p in ["A","B"]:
    for l in ["conv6","fc1"]:
        M=W[p+"_"+l+"_w"].reshape(128,-1)
        M0=W["base_"+l+"_w"].reshape(128,-1)
        delta=M-M0
        u,s,v=np.linalg.svd(delta,full_matrices=False)
        print("\n",p,l)
        print("delta norms",np.linalg.norm(delta,axis=1))
        print("top left coeff",u[:,0]*s[0])
        print("second left coeff",u[:,1]*s[1])
        print("top right vector",v[0].reshape(128,-1).sum(1) if l=="conv6" else v[0])
        if l=="conv6":
            pos=np.maximum(W["base_conv5_b"],0)
            template=np.repeat(pos,7)
            print("cosine top-right vs relu base bias5",np.dot(v[0],template)/np.linalg.norm(template))
            print("projection on bias5 template",delta@template/np.linalg.norm(template))
        else:
            print("fc1 bias changes",W[p+"_fc1_b"]-W["base_fc1_b"])

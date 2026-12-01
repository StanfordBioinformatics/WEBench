# WHY: Measure class-to-layer weight alignments to look for selective conv5 suppression.
import numpy as np
z=np.load("/work/weights.npz"); w={k:z[k] for k in z.files}
F=w["fc2_w"]; H=w["fc1_w"]; C6=w["conv6_w"][:,:,:,0]; C5=w["conv5_w"][:,:,0,:]
names=["Aby","Ben","Bri","Coc","Pyr","Kee","Leo","Min","Pug","Rag","Ber","Sam","Sco","Sia","Sph","Sta"]
fc=F-F.mean(0)
variants={
"linear":fc@H,
"posout":np.maximum(F,0)@H,
"pospaths":np.maximum(F,0)@np.maximum(H,0),
}
for key,D6 in variants.items():
    D6=D6-D6.mean(0)
    D5=D6@C6.sum(2)
    D5=D5/(np.linalg.norm(D5,axis=1,keepdims=True)+1e-20)
    scores=np.column_stack([D5@w["conv5_b"],D5@C5.mean((1,2)),
                          np.linalg.norm(D5@C5.reshape(128,-1),axis=1),
                          np.linalg.norm(D5@C5.sum(2),axis=1)])
    print("\n",key,"bias, mean, full gain, spatial-sum gain")
    for j in range(16): print(j,names[j],np.round(scores[j],5))
M=C5.reshape(128,-1)
u,s,v=np.linalg.svd(M,full_matrices=False)
print("\nconv5 singular values",s[:25])
print("bias and norm ranges",np.quantile(w["conv5_b"],[0,.25,.5,.75,1]),
      np.quantile(np.linalg.norm(M,axis=1),[0,.25,.5,.75,1]))
np.savez("/work/directions.npz", **variants)

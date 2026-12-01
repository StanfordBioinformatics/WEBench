# WHY: Derive pruning scores solely from source weights and fine-tuning changes; no behavioral targets are used.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
scores={}
for s in ("A","B"):
    d1=np.asarray(W[s+"_fc1_w"])-W["base_fc1_w"]
    d6=(np.asarray(W[s+"_conv6_w"])-W["base_conv6_w"]).reshape(128,-1)
    positive1=np.linalg.norm(np.maximum(d1,0),axis=1)
    inhibited=np.argsort(positive1)[:64]
    common=d1[inhibited].mean(0)
    common/=np.linalg.norm(common)
    fc1_score=np.linalg.norm(d1-(d1@common)[:,None]*common,axis=1)
    conv6_score=np.linalg.norm(d1,axis=0)*(
        np.linalg.norm(np.maximum(d6,0),axis=1)/np.maximum(np.linalg.norm(d6,axis=1),1e-15))
    scores[s+"_conv6_score"]=conv6_score
    scores[s+"_fc1_score"]=fc1_score
    scores[s+"_inhibition_direction"]=common
    c=np.sort(np.argsort(conv6_score)[-64:])
    h=np.sort(np.argsort(fc1_score)[-64:])
    scores[s+"_conv6_indices"]=c
    scores[s+"_fc1_indices"]=h
    print("\n",s,"conv6 retained",c)
    print(s,"conv6 boundary",[(int(j),round(float(conv6_score[j]),5)) for j in np.argsort(conv6_score)[52:76]])
    print(s,"fc1 retained",h)
    print(s,"fc1 boundary",[(int(j),round(float(fc1_score[j]),5)) for j in np.argsort(fc1_score)[52:80]])
    print(s,"inhibited-row delta SVD",np.linalg.svd(d1[inhibited],compute_uv=False)[:10])
np.savez("/work/final_packing_plan.npz",**scores)

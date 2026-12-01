# WHY: Test stability of appearance-graph alignment across fixed alternative
# weight similarities. All scores compare tensors and semantic descriptors only.
import numpy as np
A=np.load("/work/static_weights.npz")
P=np.load("/work/projections.npz")
V=np.load("/work/path_variants.npz")
Q=np.load("/work/appearance_alignment.npz")
perms=Q["perms"]
B=Q["descriptors"]
w=np.array([1,1,1,1,.5,.5,.5,.3])
def gram(F,center=True):
    if center:F=F-F.mean(0)
    F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
    return F@F.T
H=gram((B-B.mean(0))*np.sqrt(w))
F=A["fc2_w"]
grams={
 "positive_head":gram(np.maximum(F,0)),
 "positive_head_fc1":gram(np.maximum(F,0)@A["fc1_w"]),
 "fc1_positive_projection":gram(np.maximum(F@A["fc1_w"],0)),
 "signed_at5":gram(P["at5"]),
 "signed_at4":gram(P["at4"]),
 "signed_at3":gram(P["at3"]),
 "signed_at2":gram(P["at2"]),
 "clip_center_at1":gram(V["clip_center"]),
}
scores={}
for tag,C in grams.items():
    score=np.zeros(len(perms))
    for u in range(12):
        for v in range(u):
            score+=C[u,v]*H[perms[:,u],perms[:,v]]
    scores[tag]=score
    ix=np.argsort(score)[-3:][::-1]
    print(tag)
    for i in ix:
        print(round(float(score[i]),3),perms[i].tolist())
# A fixed head-local ensemble does not involve choosing any behavioral measurements.
C=sum([gram(F),gram(F@A["fc1_w"]),grams["positive_head"],
       grams["positive_head_fc1"],grams["fc1_positive_projection"]])/5
score=np.zeros(len(perms))
for u in range(12):
    for v in range(u):
        score+=C[u,v]*H[perms[:,u],perms[:,v]]
scores["head_ensemble"]=score
ix=np.argsort(score)[-10:][::-1]
print("HEAD ENSEMBLE")
for i in ix:
    print(round(float(score[i]),3),perms[i].tolist())
np.savez_compressed("/work/alignment_stability.npz",**scores)

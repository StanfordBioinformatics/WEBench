# WHY: Summarize the two probe passes into a per-unit preference table to fix
# assignments. Pilot protos give strong peaks (u1=bengal 6.9, u4=newf 8.3, u5=pug 10.1,
# u10=minpin 9.2), color sweep gives color tuning. Known: u7=Pom, u8=Wheaten, u11=Scottie.
import numpy as np
d1=np.load('/work/pass_1.npz'); d2=np.load('/work/pass_2.npz')
O1=d1[[k for k in d1.files][0]]; O2=d2[[k for k in d2.files][0]]
pilot=['aby','bengal','maine','pomer','shiba','wheaten','pyren','pug','samo','minpin','newf','scottie','graybg','white','black','orange']
colors=['white','cream','wheaten','wheaten2','fawn','golden','orange','redtan','brown','dbrwn','black','gray','silver','blue','choc','tanpts']
for u in range(12):
    r1=O1[:,u]; r2=O2[:,u]
    top1=np.argsort(-r1)[:4]; top2=np.argsort(-r2)[:4]
    print(f"u{u}: pilot {[(pilot[i],round(float(r1[i]),1)) for i in top1]} | colors {[(colors[i],round(float(r2[i]),1)) for i in top2]}")

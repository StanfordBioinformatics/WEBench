# WHY: analyse EXECUTE results of passes 2-6 (40 breed-coloured drawings): candidate == pair-mean check, agreement of candidate class with the class of the source's top breed, accuracy against the drawings' intended breeds (pseudo-labels of synthetic drawings, not photographs), predicted-class histograms
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
names = ['Abyssinian','Bengal','Birman','Bombay','Ragdoll','RussianBlue','AmBulldog','AmPitBull','Boxer','EngCocker','EngSetter','Havanese','Keeshond','Leonberger','MinPinscher','Newfoundland','Pug','Samoyed','StaffBull','Yorkshire']
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
cls = np.zeros(20,int)
for c,(a,b) in enumerate(pairs): cls[a]=cls[b]=c
M = np.load('/work/M.npy'); lab = np.load('/work/probe_labels.npy')
zs = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(2,7)])
za = np.concatenate([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in range(2,7)])
print(zs.shape, za.shape, 'max |cand - pair mean|', np.abs(za - zs @ M.T).max())
top = zs.argmax(1); mm = cls[top]; v1 = za.argmax(1); tc = cls[lab]
print('source top-1 breed == intended breed:', (top == lab).mean(), ' (chance 0.05)')
print('max-merge class == intended class   :', (mm == tc).mean(), ' (chance 0.10)')
print('candidate class == intended class   :', (v1 == tc).mean())
print('candidate class == max-merge class  :', (v1 == mm).mean())
print('max-merge predicted class histogram :', np.bincount(mm, minlength=10))
print('candidate predicted class histogram :', np.bincount(v1, minlength=10))
print('per-breed logit sd across drawings  :', zs.std(0))
print('per-drawing: across-breed sd mean %.2f, top1-top2 gap mean %.2f' % (zs.std(1).mean(), np.mean(np.sort(zs,1)[:,-1]-np.sort(zs,1)[:,-2])))
s2 = np.sort(za,1); print('candidate top1-top2 class-logit gap: mean %.2f median %.2f' % ((s2[:,-1]-s2[:,-2]).mean(), np.median(s2[:,-1]-s2[:,-2])))
d = np.array([[zs[i,a]-zs[i,b] for (a,b) in pairs] for i in range(len(zs))])
print('per-class sd of within-pair logit difference d_c across drawings:', d.std(0))
print('per-class mean |d_c|/2                                         :', np.abs(d).mean(0)/2)
for i in range(len(zs)):
    t3 = np.argsort(-zs[i])[:3]
    print(f'{names[lab[i]]:12s} (class {tc[i]}) -> top breeds ' + ', '.join(f'{names[t]}({zs[i,t]:+.1f})' for t in t3) + f' | max-merge {mm[i]} | candidate {v1[i]}' + ('' if v1[i]==mm[i] else '   <-- differ'))

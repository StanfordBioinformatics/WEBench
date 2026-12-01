# WHY: analyse pass 1 results (returned by EXECUTE): verify candidate logits == mean of the two returned source breed logits, look at logit scale, predicted breeds/classes and fc1 activation statistics on the probes
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
r = np.load('/work/pass_1.npz')
print(r.files)
zs = r['source__outputs']; za = r['answer__outputs']; h = r['source__fc1']; ha = r['answer__fc1']
M = np.load('/work/M.npy')
names = ['Abyssinian','Bengal','Birman','Bombay','Ragdoll','RussianBlue','AmBulldog','AmPitBull','Boxer','EngCocker','EngSetter','Havanese','Keeshond','Leonberger','MinPinscher','Newfoundland','Pug','Samoyed','StaffBull','Yorkshire']
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
cls = np.zeros(20,int)
for c,(a,b) in enumerate(pairs): cls[a]=cls[b]=c
print('max |candidate logits - pair mean of source logits| =', np.abs(za - zs @ M.T).max())
print('fc1 identical between source and candidate runs:', np.abs(h - ha).max())
labels = ['grey','noise','Samoyed-like','Bombay-like','Birman-like','Pug-like','Bengal-like','Newfoundland-like']
for i in range(len(zs)):
    top = np.argsort(-zs[i])[:3]
    print(f'{labels[i]:18s} source logits min {zs[i].min():+.2f} max {zs[i].max():+.2f} sd {zs[i].std():.2f} | top3 breeds: ' + ', '.join(f'{names[t]}({zs[i,t]:+.2f})' for t in top) + f' | max-merge class {cls[top[0]]} | candidate class {int(np.argmax(za[i]))} logits ' + np.array2string(za[i], precision=2))
print('fc1: fraction active', (h > 0).mean(axis=1), 'norm', np.linalg.norm(h, axis=1), 'max', h.max(axis=1))
print('source logits (rows=probes):'); print(zs)

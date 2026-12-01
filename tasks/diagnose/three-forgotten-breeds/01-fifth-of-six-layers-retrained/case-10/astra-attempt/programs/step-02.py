# WHY: Measure class-specific alignments of conv5 parameters using downstream weight products only.
import numpy as np
w=np.load('/work/weights.npz')
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F=w['fc2_w']-w['fc2_w'].mean(axis=0)
H=w['fc1_w']
S6=w['conv6_w'].sum(axis=(2,3))
S5=w['conv5_w'].sum(axis=(2,3))
D6=F@H
D5=D6@S6
for tag,D in [('head',F),('conv6',D6),('conv5',D5)]:
    print(tag, 'direction norms:',np.linalg.norm(D,axis=1))
    print(tag, 'direction sums:',D.sum(axis=1))
print('fc2 biases',w['fc2_b'])
print('D6 dot b6', D6@w['conv6_b'])
print('D5 dot b5', D5@w['conv5_b'])
print('D5 dot sum W5', D5@S5.sum(axis=1))
print('D5 dot rownorm W5',D5@np.linalg.norm(w['conv5_w'].reshape(128,-1),axis=1))
print('D5 dot row negative mass',D5@np.maximum(-w['conv5_w'],0).sum(axis=(1,2,3)))
print('D5 positive sum',np.maximum(D5,0).sum(axis=1))
print('D5 negative sum',np.maximum(-D5,0).sum(axis=1))
print('D5 W5 path norm', np.linalg.norm(D5@w['conv5_w'].reshape(128,-1),axis=1))
print('D6 W6 path norm',np.linalg.norm(D6@w['conv6_w'].reshape(128,-1),axis=1))
print('D5 W5 summed path norm',np.linalg.norm(D5@S5,axis=1))
print('D5 W5 mean plus b alignment', D5@(w['conv5_b']+S5.sum(axis=1)))
for k in ['conv2','conv3','conv4','conv5','conv6']:
    s=w[k+'_w'].sum(axis=(1,2,3)); b=w[k+'_b']
    print(k,'kernel sum/bias correlation',np.corrcoef(s,b)[0,1],
          'bias vs negative sum slope',(-s@b)/(s@s), 
          'sum quantiles', np.quantile(s,[0,.1,.5,.9,1]))
np.savez('/work/directions.npz',F=F,D6=D6,D5=D5,S5=S5,S6=S6)

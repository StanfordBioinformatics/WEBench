# WHY: Attribute changes in linear classifier paths to each part of the provisional edit using weight products only.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=160)
idx=[3,4,8,11,9,0,5,6]
for a,b in [(0,0),(.016,0),(.016,.016),(.016,.032),(.010,.022)]:
 M,P=build(base_a=a,select_a=b); A=M[:,:128];B=P[:,:128]
 T=centered(B)@A
 # measure margins in weight coordinates, not logit margins
 print('a,b',a,b,'path sds',T.std(1)[idx], 'means',T.mean(1)[idx])
 for t,ss in zip(targets,Gs):
  d=T[t]-T[ss]
  print(t,'mean contrasts',np.round(d.mean(1),3),'norms',np.round(np.linalg.norm(d,axis=1),2),'within-group channel-top fraction',
  np.round(np.bincount(T[np.r_[t,ss]].argmax(0),minlength=4)/128,2))

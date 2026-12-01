# WHY: Measure strength and spread of each nondestination row's weight contrast with its proposed destination at both head layers.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
v=W['fc2_w']; A=W['fc1_w']
for G,t in [([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]:
    print("group",G,"dest",t)
    for name,U in [('fc2',v),('fc2 x fc1',v@A),('fc2(centered) x fc1',(v-v.mean(1,keepdims=True))@A)]:
        print(name, "loss-dest mean, std, upper 5%, max, posfrac, and other-loss mean std posfrac")
        for l in G:
            if l==t:continue
            x=U[l]-U[t]
            y=U[l]-U[[i for i in G if i not in (l,t)]].mean(0)
            print(l,np.round([x.mean(),x.std(),np.quantile(x,.95),x.max(),np.mean(x>0),y.mean(),y.std(),np.mean(y>0)],3))
        print("Top output (all labels) weight fraction",np.round([(U.argmax(0)==q).mean() for q in G],3))

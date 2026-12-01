# WHY: Locate exactly which law fails: print the first few mismatching steps in detail.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
grp = {1:'A',10:'A',22:'A',23:'A', 5:'B',9:'B',14:'B',35:'B', 17:'C',18:'C',29:'C',33:'C', 11:'D',37:'D',38:'D',40:'D'}
T = {('A',(1,1)):22, ('A',(1,-1)):37, ('A',(-1,1)):33, ('A',(-1,-1)):18,
     ('B',(1,1)):23, ('B',(1,-1)):17, ('B',(-1,1)):9,  ('B',(-1,-1)):1,
     ('C',(1,1)):14, ('C',(1,-1)):5,  ('C',(-1,1)):38, ('C',(-1,-1)):35,
     ('D',(1,1)):29, ('D',(1,-1)):11, ('D',(-1,1)):10, ('D',(-1,-1)):40}
cnt = S[:,:,41]/8.0
shown=0
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        combo = (int(X[i,t,0]), int(X[i,t,1]))
        ns = T[(grp[hot], combo)]
        nhot = [u for u in units if S[i,t,u] > 0]; nhot=nhot[0] if nhot else None
        if nhot != ns:
            print(f"seq{i} t={t}: prev hot={hot} grp={grp[hot]} combo={combo} -> predicted {ns}, actual {nhot}")
            print("   prev FSM vec:", np.round(S[i,t-1,units],4))
            print("   cur  FSM vec:", np.round(S[i,t,units],4))
            print("   x_t:", X[i,t])
            shown+=1
            if shown>=4: break
    if shown>=4: break

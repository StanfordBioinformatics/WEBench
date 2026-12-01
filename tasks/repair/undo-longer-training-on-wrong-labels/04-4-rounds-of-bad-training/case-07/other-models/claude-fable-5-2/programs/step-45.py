# WHY: Weights-only check of the "concentrated boost" hypothesis for the boosted rows: compare a boosted row's mean vote on units that vote for its look-alike suppressed breeds versus the remaining units, against the same statistic for the natural unaffected look-alike pair (BritSH/RusBlue) and for suppressed rows among themselves.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; G=d['G']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
dead = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0, 41]
live = np.ones(128,bool); live[dead] = False
def delta(row, proxy, lab):
    pos = live & (proxy > np.median(proxy[live])); neg = live & ~(proxy > np.median(proxy[live]))
    dlt = G[row][pos].mean() - G[row][neg].mean()
    se = np.sqrt(G[row][pos].var()/pos.sum() + G[row][neg].var()/neg.sum())
    # regression slope of row on proxy as well
    sl = np.polyfit(proxy[live], G[row][live], 1)[0]
    print('%-46s mean diff (upper-half vs lower-half of proxy) %.4f (se %.4f) ; slope %.3f ; corr %.3f' % (lab, dlt, se, sl, np.corrcoef(proxy[live], G[row][live])[0,1]))
print('natural look-alike references (unaffected):')
delta(2, G[7], 'BritSH on RusBlue votes')
delta(7, G[2], 'RusBlue on BritSH votes')
delta(1, G[10], 'Bombay on Sphynx votes')
delta(10, G[1], 'Sphynx on Bombay votes')
delta(1, G[7], 'Bombay on RusBlue votes')
print('boosted rows on their suppressed look-alikes (mean of the three):')
delta(3, G[[4,8,11]].mean(0), 'GrPyr on mean(Hav,Sam,Wheat) votes')
delta(9, G[[0,5,6]].mean(0), 'Siamese on mean(Birman,Persian,Ragdoll) votes')
for a in [4,8,11]: delta(3, G[a], 'GrPyr on %s votes' % names[a])
for a in [0,5,6]: delta(9, G[a], 'Siamese on %s votes' % names[a])
print('suppressed rows on their look-alikes:')
for a,others in [(4,[8,11]),(8,[4,11]),(11,[4,8]),(0,[5,6]),(5,[0,6]),(6,[0,5])]:
    delta(a, G[others].mean(0), '%s on mean of other suppressed in group' % names[a])
for a,b in [(4,3),(8,3),(11,3),(0,9),(5,9),(6,9)]:
    delta(a, G[b], '%s on %s votes' % (names[a], names[b]))
print('cross-group controls:')
delta(3, G[[0,5,6]].mean(0), 'GrPyr on mean suppressed cats')
delta(9, G[[4,8,11]].mean(0), 'Siamese on mean suppressed dogs')
delta(2, G[[0,5,6]].mean(0), 'BritSH on mean suppressed cats')
delta(7, G[[0,5,6]].mean(0), 'RusBlue on mean suppressed cats')

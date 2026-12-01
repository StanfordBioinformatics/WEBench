# print alphas explicitly
for gid,g in enumerate(groups):
    rep=g[0]
    hr=Hs[:,rep]
    print('group',gid,'rep',rep)
    for j in g:
        hj=Hs[:,j]
        alpha=(hr@hj)/(hr@hr)
        print('  j',j,'alpha %.10f'%alpha)

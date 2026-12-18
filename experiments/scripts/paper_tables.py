import sys, collections, math, json, numpy as np
sys.path.insert(0,'/work/experiments/scripts'); import formula_general as fg
from scipy import stats
models=["Qwen","Mistral","Qwen4","Gemma31"]  # 2026-12-13: gpt-oss removed from the paper; dense gemma-4-31B added 2026-12-14
own={}; C=None; ids={}
for m in models:
    rows,C=fg.load(m); own[m]=[(c['labels'][0],c['y'],y) for _,c,y in rows if len(c['labels'])==1]
gem=[(c['labels'][0],c['y']) for c in C['cases'] if len(c['labels'])==1]
# paired, same cases
print("== paired on the same cases (gemma's answer vs model's answer), per mutation n>=10")
for m in models:
    d=collections.defaultdict(lambda:[[],[]])
    for l,yg,ym in own[m]: d[l][0].append(yg); d[l][1].append(ym)
    ks=[k for k in d if len(d[k][0])>=10]
    x=[np.mean(d[k][0]) for k in ks]; y=[np.mean(d[k][1]) for k in ks]
    r=stats.spearmanr(x,y); print(f"  {m:8s} {len(ks)} mutations rho {r[0]:+.2f} p {r[1]:.1e}")
    dc=collections.defaultdict(lambda:[[],[]])
    for l,yg,ym in own[m]: k=l.split('@')[0]; dc[k][0].append(yg); dc[k][1].append(ym)
    ks=[k for k in dc if len(dc[k][0])>=20]
    r=stats.spearmanr([np.mean(dc[k][0]) for k in ks],[np.mean(dc[k][1]) for k in ks]); print(f"  {'':8s} {len(ks)} classes rho {r[0]:+.2f} p {r[1]:.1e}")
# class table
H={'gemma':collections.defaultdict(list)}
for l,y in gem: H['gemma'][l.split('@')[0]].append(y)
for m in models:
    H[m]=collections.defaultdict(list)
    for l,_,y in own[m]: H[m][l.split('@')[0]].append(y)
G=collections.defaultdict(set)
for l,_ in gem: G[l.split('@')[0]].add(l.split('@')[1] if '@' in l else '-')
print("\n== classes: gemma h (n), npreds, then models h (n)")
for k in sorted(H['gemma'],key=lambda k:np.mean(H['gemma'][k])):
    print(f"{k:28s} {len(G[k]):2d} " + "  ".join(f"{np.mean(H[m][k]):.3f}({len(H[m][k])})" if H[m].get(k) else "  -  " for m in H))
# Kendall W over classes present n>=20 in all 5
ks=[k for k in H['gemma'] if all(len(H[m].get(k,[]))>=20 for m in H)]
R=np.array([stats.rankdata([np.mean(H[m][k]) for k in ks]) for m in H]); mm,n=R.shape
S=((R.sum(0)-R.sum(0).mean())**2).sum(); W=12*S/(mm**2*(n**3-n)); chi=mm*(n-1)*W
print(f"\nKendall W over {n} classes, {mm} models: {W:.2f}, chi2 {chi:.1f} df {n-1} p {1-stats.chi2.cdf(chi,n-1):.1e}")
D={m:collections.defaultdict(list) for m in H}
for l,y in gem: D['gemma'][l].append(y)
for m in models:
    for l,_,y in own[m]: D[m][l].append(y)
ks=[k for k in D['gemma'] if all(len(D[m].get(k,[]))>=10 for m in D)]
R=np.array([stats.rankdata([np.mean(D[m][k]) for k in ks]) for m in D]); mm,n=R.shape
S=((R.sum(0)-R.sum(0).mean())**2).sum(); W=12*S/(mm**2*(n**3-n)); chi=mm*(n-1)*W
print(f"Kendall W over {n} mutations, {mm} models: {W:.2f}, chi2 {chi:.1f} df {n-1} p {1-stats.chi2.cdf(chi,n-1):.1e}")
json.dump({m:{k:[int(sum(v)),len(v)] for k,v in D[m].items()} for m in D},open('experiments/data/formula-q1/paper-mutations.json','w'))

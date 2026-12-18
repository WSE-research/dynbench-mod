import sys, collections, itertools, math, json, numpy as np
sys.path.insert(0,'/work/experiments/scripts'); import formula_general as fg
from scipy import stats
rng=np.random.default_rng(1)
models=["Qwen","Mistral","Qwen4","Gemma31"]  # 2026-12-13: gpt-oss removed from the paper; dense gemma-4-31B added 2026-12-14
own={}; C=None
for m in models:
    rows,C=fg.load(m); own[m]=[(c['labels'][0],c['base'],y) for _,c,y in rows if len(c['labels'])==1]
gem=[(c['labels'][0],c['base'],c['y']) for c in C['cases'] if len(c['labels'])==1]
own={'gemma':gem,**own}
def hs(obs,key=lambda l:l):
    d=collections.defaultdict(list)
    for l,b,y in obs: d[key(l)].append(y)
    return d
def reliab(obs,key,mn,reps=200):
    d=hs(obs,key); ks=[k for k in d if len(d[k])>=mn]; rs=[]
    for _ in range(reps):
        a=[];b=[]
        for k in ks:
            v=np.array(d[k]); rng.shuffle(v); h=len(v)//2; a.append(v[:h].mean()); b.append(v[h:].mean())
        r=stats.spearmanr(a,b)[0]; rs.append(2*r/(1+r))
    return float(np.mean(rs))
res={}
for lvl,key,mn in [("mutation",lambda l:l,10),("class",lambda l:l.split('@')[0],20)]:
    rel={m:reliab(o,key,mn) for m,o in own.items()}
    print(f"\n== {lvl}: split-half reliability (Spearman-Brown):", {m:round(v,2) for m,v in rel.items()})
    G=hs(gem,key)
    # significant gemma pairs (two-proportion z, p<0.01) among keys with n>=mn
    ks=[k for k in G if len(G[k])>=mn]
    pairs=[]
    for a,b in itertools.combinations(ks,2):
        na,nb=len(G[a]),len(G[b]); pa,pb=np.mean(G[a]),np.mean(G[b]); p=(sum(G[a])+sum(G[b]))/(na+nb)
        se=math.sqrt(p*(1-p)*(1/na+1/nb)) if 0<p<1 else 0
        if se and abs(pa-pb)/se>2.576: pairs.append((a,b) if pa<pb else (b,a))
    print(f"gemma pairs ordered at p<0.01: {len(pairs)} of {len(ks)*(len(ks)-1)//2}")
    for m in models:
        D=hs(own[m],key); ok=[k for k in ks if len(D.get(k,[]))>=mn]
        x=[np.mean(G[k]) for k in ok]; y=[np.mean(D[k]) for k in ok]
        rho=stats.spearmanr(x,y)[0]; dis=rho/math.sqrt(rel['gemma']*rel[m])
        # concordance on gemma-significant pairs
        conc=disc=tie=0; sconc=sdisc=0
        for a,b in pairs:
            if a in ok and b in ok:
                da,db=np.mean(D[a]),np.mean(D[b])
                if db>da: conc+=1
                elif db<da: disc+=1
                else: tie+=1
                na,nb=len(D[a]),len(D[b]); p=(sum(D[a])+sum(D[b]))/(na+nb); se=math.sqrt(p*(1-p)*(1/na+1/nb)) if 0<p<1 else 0
                if se and (db-da)/se>1.96: sconc+=1
                if se and (da-db)/se>1.96: sdisc+=1
        # bootstrap CI for rho over bases
        print(f"  {m:8s} keys {len(ok):3d}  rho {rho:+.2f}  disattenuated {dis:+.2f}  pairs same order {conc}/{conc+disc+tie} ({conc/(conc+disc+tie):.0%}), reversed {disc}, tie {tie}; significant same {sconc}, significant reversed {sdisc}")
        res[(lvl,m)]=dict(keys=len(ok),rho=rho,dis=dis,conc=conc,n=conc+disc+tie,disc=disc,sconc=sconc,sdisc=sdisc)

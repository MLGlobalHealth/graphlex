import json,re,os,sys,random
from math import comb
random.seed(0); J=sys.argv[1]  # the co-author's joint-analysis dir
PAT=re.compile(r"^\W*(?:Query\s*)?(\d+)\W*\s+(CLASS\d+)\b",re.I|re.M)
man=json.load(open('joint/manifest5.json'))
def ans(f,fld):
    if not os.path.exists(f): return None
    return {int(i):c.upper() for i,c in PAT.findall(json.load(open(f)).get(fld) or '')}
def get(cfg,seed,u,c):
    fn=f'hetionet_seed{seed}_{c}' if u=='orig' else f'hetx_seed{seed}_{u}_{c}'
    if cfg=='off': return ans(f'runs/claude-opus-4-8_effort-low_thinkoff/jt_{fn}.json','text')
    if seed in ('11','22','33'): return ans(f'{J}/model_comparison/opus-4-8/{fn}.json' if u=='orig' else f'{J}/more_queries/out/opus-4-8/{fn}.json','result')
    return ans(f'runs/claude-opus-4-8_defaultsys/jt_{fn}.json','text')
def rows(cfg):
    rs=[];miss=0;absent=[]
    for k,m in man.items():
        seed,u=k.split('_'); a={c:get(cfg,seed,u,c) for c in ['A','B','AB']}
        if any(v is None for v in a.values()): absent.append(k); continue
        for i,(_,t) in enumerate(m['truth']):
            r={'seed':seed,'t':t}
            for c in a: r['llm_'+c]=a[c].get(i,'MISSING'); miss+=i not in a[c]
            for kk,v in m['pred'].items(): r[kk]=v[i]
            rs.append(r)
    return rs,miss,absent
def bal(rs,key):
    cl=sorted({r['t'] for r in rs}); return sum(sum(r[key]==c for r in rs if r['t']==c)/sum(r['t']==c for r in rs) for c in cl)/len(cl)
def sm(rs,key):
    ss=sorted({r['seed'] for r in rs}); return sum(bal([r for r in rs if r['seed']==s],key) for s in ss)/len(ss)
def boot(rs,f,B=3000):
    by={}
    for r in rs: by.setdefault(r['seed'],[]).append(r)
    o=[]
    for _ in range(B):
        x=[]
        for s in by: x+=random.choices(by[s],k=len(by[s]))
        o.append(f(x))
    o.sort(); return f'{f(rs):+.3f} [{o[int(.025*B)]:+.3f},{o[int(.975*B)]:+.3f}]'
def bp(w,l):
    n=w+l;k=min(w,l);return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
for cfg,title in [('off','Opus 4.8 thinking off'),('on',"Opus 4.8 the co-author's settings (her draws 11-33, mine 44/55)")]:
    for sub,name in [(None,'all draws'),(('11','22','33'),'draws 11-33 only')]:
        rs,miss,absent=rows(cfg)
        if sub: rs=[r for r in rs if r['seed'] in sub]
        if not rs: continue
        print(f'\n===== {title} | {name}: {len(rs)} queries, draws {sorted({r["seed"] for r in rs})}, unparsed {miss}, units absent {len(absent)}')
        for m in ['llm','logreg','nbrvote']: print(f'  {m:8s}', '  '.join(f'{c} {boot(rs,lambda x,k=m+"_"+c:sm(x,k))}' for c in ['A','B','AB']))
        if not sub: print('  llm AB per draw', {s:round(bal([r for r in rs if r['seed']==s],'llm_AB'),3) for s in sorted({r['seed'] for r in rs})})
        d=lambda a,b:(lambda x:sm(x,a)-sm(x,b))
        for lab,f in [('llm AB - B',d('llm_AB','llm_B')),('llm AB - A',d('llm_AB','llm_A')),('logreg AB - B',d('logreg_AB','logreg_B')),('nbrvote AB - B',d('nbrvote_AB','nbrvote_B')),
                      ('llm - logreg (A)',d('llm_A','logreg_A')),('llm - logreg (B)',d('llm_B','logreg_B')),('llm - logreg (AB)',d('llm_AB','logreg_AB')),
                      ('llm - nbrvote (AB)',d('llm_AB','nbrvote_AB')),('(llm AB-B) - (logreg AB-B)',lambda x:sm(x,'llm_AB')-sm(x,'llm_B')-sm(x,'logreg_AB')+sm(x,'logreg_B'))]:
            print(f'  {lab:28s} {boot(rs,f)}')
        w=sum(r['llm_B']!=r['t'] and r['llm_AB']==r['t'] for r in rs); l=sum(r['llm_B']==r['t'] and r['llm_AB']!=r['t'] for r in rs); print(f'  AB vs B: corrected {w}, broken {l}, exact p={bp(w,l):.4g}')

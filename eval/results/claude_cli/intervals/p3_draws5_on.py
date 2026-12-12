"""27 datasets, five draws, Opus 4.8 with thinking on: the co-author's Batch API scores for draws 11-33
(llm_benchmark.csv) plus claude -p default settings for draws 44, 55. LR recomputed on the same draws.
  python intervals/p3_draws5_on.py <dir with benchmark.csv, llm_benchmark.csv>"""
import csv,json,re,gzip,glob,random,collections,sys,os
random.seed(0); J=sys.argv[1]
PAT=re.compile(r"^\W*(?:Query\s*|Q)?(\d+)\W*\s+(CLASS\d+)\b",re.I|re.M)
def bal(t,p):
    cl=sorted(set(t)); return sum(sum(b==c for a,b in zip(t,p) if a==c)/t.count(c) for c in cl)/len(cl)
v=collections.defaultdict(dict); miss=0; n=0
for r in csv.DictReader(open(f'{J}/llm_benchmark.csv')):
    if r['task']=='graph' and r['labels_per_class']=='5' and r['status']=='scored' and r['method']=='llm_claude-opus-4-8': v['opus'][(r['dataset'],r['seed'])]=float(r['balanced_accuracy'])
for f in sorted(glob.glob('p3draws/out/*.jsonl.gz')):
    for l in gzip.open(f):
        r=json.loads(l); k=(r['dataset'],str(r['seed'])); t=[c for _,c in r['truth']]
        for m in ('graphlex','graphlex_comp'): v[m][k]=bal(t,r['logreg'][m]['pred'])
        for cfg,d in (('off','claude-opus-4-8_effort-low_thinkoff'),('cli','claude-opus-4-8_defaultsys')):
            a=f'runs/{d}/{r["id"]}.json'
            if os.path.exists(a):
                dd={int(i):c.upper() for i,c in PAT.findall(json.load(open(a))['text'] or '')}
                s=bal(t,[dd.get(i,'X') for i,_ in r['truth']]); v['off' if cfg=='off' else 'clion'][k]=s
                if cfg=='cli': v['opus'][k]=s; miss+=sum(i not in dd for i,_ in r['truth']); n+=1
print('thinking-on claude -p answers',n,'unparsed queries',miss)
ds=sorted({d for d,s in v['graphlex']}-{'ENZYMES','PTC_MR'}); print(len(ds),'datasets')
A=['11','22','33','44','55']
NL=[d for d in ds if any(abs(v['graphlex'][(d,s)]-v['graphlex_comp'][(d,s)])>1e-12 for s in A)]
print('datasets where LR with proportions differs (node labels):',len(NL),NL)
def run(S,label,dsel=ds,ms=('opus','graphlex','graphlex_comp')):
    S=[s for s in S if all((d,s) in v[ms[0]] for d in dsel)]
    if not S: print(label,'incomplete'); return
    def stat(m,r,dd,ss): return sum(sum(v[m][(d,s)]-(v[r][(d,s)] if r else 0) for s in ss)/len(ss) for d in dd)/len(dd)
    def ci(m,r=None):
        o=sorted(stat(m,r,[random.choice(dsel) for _ in dsel],[random.choice(S) for _ in S]) for _ in range(4000)); return f'{stat(m,r,dsel,S):+.3f} [{o[100]:+.3f},{o[3899]:+.3f}]'
    print(f'\n== {label}: draws {S}, {len(dsel)} datasets')
    for m in ms: print(f'  {m:14s} {ci(m)}   per draw {[round(stat(m,None,dsel,[s]),3) for s in S]}')
    for b in ms[1:]: print(f'  {ms[0]} - {b}: {ci(ms[0],b)}   datasets where ahead {sum(stat(ms[0],b,[d],S)>0 for d in dsel)}/{len(dsel)}')
run(['11','22','33'],'her three draws (Batch API)'); run(A,'five draws, thinking on'); run(['44','55'],'new draws only (claude -p, thinking on)')
run(A,'five draws, thinking on, without node labels',[d for d in ds if d not in NL]); run(A,'five draws, thinking on, with node labels',NL)
run(['44','55'],'draws 44,55: thinking on vs off, same prompts',ds,('clion','off'))

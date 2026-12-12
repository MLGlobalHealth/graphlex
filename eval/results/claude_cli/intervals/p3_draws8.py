import csv,json,re,gzip,glob,random,collections,sys,os
random.seed(0); J=sys.argv[1]
PAT=re.compile(r"^\W*(?:Query\s*)?(\d+)\W*\s+(CLASS\d+)\b",re.I|re.M)
def bal(t,p):
    cl=sorted(set(t)); return sum(sum(b==c for a,b in zip(t,p) if a==c)/t.count(c) for c in cl)/len(cl)
ref=collections.defaultdict(dict)
for r in csv.DictReader(open(f'{J}/benchmark.csv')):
    if r['task']=='graph' and r['labels_per_class']=='5' and r['status']=='scored': ref[r['method']][(r['dataset'],r['seed'])]=float(r['balanced_accuracy'])
v=collections.defaultdict(dict); ident=collections.Counter(); miss=0; nans=0
for f in sorted(glob.glob('p3draws/out/*.jsonl.gz')):
    for x in json.load(open(f.replace('.jsonl.gz','.report.json'))): ident[x['identical_to_committed']]+=1
    for l in gzip.open(f):
        r=json.loads(l); k=(r['dataset'],str(r['seed'])); t=[c for _,c in r['truth']]
        for m in ('graphlex','graphlex_comp'): v[m][k]=bal(t,r['logreg'][m]['pred'])
        a=f'runs/claude-opus-4-8_effort-low_thinkoff/{r["id"]}.json'
        if os.path.exists(a):
            d={int(i):c.upper() for i,c in PAT.findall(json.load(open(a))['text'] or '')}; miss+=sum(i not in d for i,_ in r['truth']); nans+=1
            v['opus']=v['opus']; v['opus'][k]=bal(t,[d.get(i,'X') for i,_ in r['truth']])
print('prompts byte-identical to the co-author (her 3 draws):',dict(ident))
for m in ('graphlex','graphlex_comp'):
    d=[abs(v[m][k]-ref[m][k]) for k in ref[m] if k in v[m]]; print(f'{m}: my LR vs benchmark.csv on her draws: {sum(x<1e-9 for x in d)}/{len(d)} equal, max diff {max(d):.3f}')
print('Opus answers',nans,'unparsed queries',miss)
ds=sorted({d for d,s in v['graphlex']}-{'ENZYMES','PTC_MR'}); print(len(ds),'datasets')
def run(S,label):
    S=[s for s in S if all((d,s) in v['opus'] for d in ds)]
    if not S: print(label,'no complete draws yet'); return
    def stat(m,r,dd,ss): return sum(sum(v[m][(d,s)]-(v[r][(d,s)] if r else 0) for s in ss)/len(ss) for d in dd)/len(dd)
    def ci(m,r=None):
        o=sorted(stat(m,r,[random.choice(ds) for _ in ds],[random.choice(S) for _ in S]) for _ in range(4000)); return f'{stat(m,r,ds,S):+.3f} [{o[100]:+.3f},{o[3899]:+.3f}]'
    def ci_s(m,r=None):  # draws only, datasets fixed
        o=sorted(stat(m,r,ds,[random.choice(S) for _ in S]) for _ in range(4000)); return f'[{o[100]:+.3f},{o[3899]:+.3f}]'
    print(f'\n== {label}: draws {S}')
    for m in ['opus','graphlex','graphlex_comp']: print(f'  {m:14s} {ci(m)}   per draw {[round(stat(m,None,ds,[s]),3) for s in S]}')
    for a,b in [('opus','graphlex_comp'),('opus','graphlex')]: print(f'  {a} - {b}: {ci(a,b)}   resampling draws only {ci_s(a,b)}   datasets where opus ahead {sum(stat(a,b,[d],S)>0 for d in ds)}/{len(ds)}')
run(['11','22','33'],'three draws'); run(['11','22','33','44','55','66','77','88'],'eight draws'); run(['44','55','66','77','88'],'new draws only')

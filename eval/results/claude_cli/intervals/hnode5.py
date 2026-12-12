import json,re,os,sys,random,warnings,numpy as np,networkx as nx
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore'); random.seed(0)
J,C=sys.argv[1],sys.argv[2]
D=f'{J}/het_node/hetionet_node'; H=f'{J}/seth_bundle/hetionet-node'; R=f'{J}/seth_bundle/joint-analysis/recovered/hetionet_node_41stats'; O=f'{H}/arc_bundle/hetionet_node'
sp=json.load(open(f'{O}/splits.json')); F=np.load(f'{O}/feats.npz'); y=F['y']; N=len(y); S5=[str(s) for s in sp['seeds']]
assert sp==json.load(open(f'{D}/splits.json'))
PAT=re.compile(r"^\W*(?:Query\s*)?(\d+)\W*\s+(CLASS\d+)\b",re.I|re.M)
def bal(t,p): t,p=np.asarray(t),np.asarray(p); return float(np.mean([np.mean(p[t==c]==c) for c in np.unique(t)]))
def tr(s,b=5): o=sp['splits'][s]['train_order']; return [i for c in o for i in o[c][:b]]
ENCS=["graphpfn","gcc","small_structural_encoder","graphmae","gmn","mbagcn","random_sage","random_mp"]
pred={}
for e in ENCS:
    for c in 'AB':
        X=np.nan_to_num(np.load(f'{D}/arc_out/emb_{e}_{c}.npy'))
        for s in S5:
            te=sp['splits'][s]['test']; pred[(e,c,s)]=dict(zip(te,LogisticRegression(max_iter=5000).fit(X[tr(s)],y[tr(s)]).predict(X[te])))
for k in 'AB':
    G=nx.Graph();G.add_nodes_from(range(N));G.add_edges_from(nx.read_edgelist(f'{O}/graph/{k}.edgelist',nodetype=int).edges())
    S=np.hstack([F[f'{k}_ego35'],F[f'{k}_node6']]); com=nx.community.louvain_communities(G,seed=0);cid=np.zeros(N,int)
    for j,c in enumerate(com):
        for v in c:cid[v]=j
    A=nx.to_scipy_sparse_array(G,nodelist=range(N),format='csr')
    for name in ['lr','lrpos']:
        for s in S5:
            t=tr(s);te=sp['splits'][s]['test'];yt=y[t];X=StandardScaler().fit(S[t]).transform(S);parts=[X]
            if name=='lrpos':
                parts.append(np.array([[np.sum((cid[t]==cid[v])&(yt==c)) for c in range(4)] for v in range(N)],float))
                nb=(A@A[t].T).toarray();parts.append(np.stack([nb[:,yt==c].sum(1) for c in range(4)],1))
            Z=np.hstack(parts);Z[:,X.shape[1]:]=np.log1p(Z[:,X.shape[1]:])
            pred[(name,k,s)]=dict(zip(te,LogisticRegression(max_iter=5000).fit(Z[t],yt).predict(Z[te])))
REF=ENCS+['lr','lrpos']
def llm(man,d,prefix,c,s,fld):
    out={}
    for k in sorted(x for x in man if x.startswith(f'{prefix}_{c}_seed{s}_part')):
        f=f'{d}/{k}.json'
        if not os.path.exists(f): return None
        a={int(i):t.upper() for i,t in PAT.findall(json.load(open(f)).get(fld) or '')}
        for (i,t),n in zip(man[k]['truth'],man[k]['nodes']): out[n]=(t,a.get(i,'MISSING'))
    return out or None
mJ=json.load(open(f'{R}/manifest.json')); mJp=json.load(open(f'{H}/position_and_reasoning/prompts_pos/manifest.json'))
mM=json.load(open(f'{C}/hetnode/manifest.json')); mMp=json.load(open(f'{C}/hetnode/prompts_pos/manifest.json'))
print('stats manifests agree on the co-author draws:',all(mM[k]==mJ[k] for k in mJ),'| position manifests agree:',all(mMp[k]==mJp[k] for k in mJp))
T=f'{C}/runs/claude-opus-4-8_effort-low_thinkoff'; DS=f'{C}/runs/claude-opus-4-8_defaultsys'
def src(cfg,pre,c,s):
    if cfg=='off': return llm(mM if pre=='hnode' else mMp,T,pre,c,s,'text')
    if s in ('11','22','33'): return llm(mJ,f'{R}/answers_opus-4-8',pre,c,s,'result') if pre=='hnode' else llm(mJp,f'{H}/position_and_reasoning/answers',pre,c,s,'result')
    return llm(mM if pre=='hnode' else mMp,DS,pre,c,s,'text')
def sm(rs,k):
    ss=sorted({r['seed'] for r in rs}); return sum(bal([r['t'] for r in rs if r['seed']==s],[r[k] for r in rs if r['seed']==s]) for s in ss)/len(ss)
def boot(rs,f,B=2000):
    by={}
    for r in rs: by.setdefault(r['seed'],[]).append(r)
    o=[]
    for _ in range(B):
        x=[]
        for s in by: x+=random.choices(by[s],k=len(by[s]))
        o.append(f(x))
    o.sort();return f'{f(rs):+.3f} [{o[int(.025*B)]:+.3f},{o[int(.975*B)]:+.3f}]'
allrows={}
for cfg,title in [('off','Opus 4.8 thinking off (claude -p, no system prompt)'),('on','Opus 4.8 the co-author settings (thinking on): her draws 11-33 + my draws 44,55')]:
    print('\n=====',title)
    for c,name in [('A','PPI'),('B','pathways')]:
        rows=[]
        for s in S5:
            a=src(cfg,'hnode',c,s); b=src(cfg,'hpos',c,s); ab=src(cfg,'hnode','AB',s)
            if a is None or b is None: print('  missing',c,s); continue
            assert set(a)==set(sp['splits'][s]['test'])==set(b)
            tok={int(y[n]):t for n,(t,_) in a.items()}
            for n in a:
                r={'seed':s,'t':a[n][0],'llm':a[n][1],'llmpos':b[n][1]}
                for e in REF: r[e]=tok[int(pred[(e,c,s)][n])]
                rows.append(r)
        allrows[(cfg,c)]=rows
        print(f' {name}: draws {sorted({r["seed"] for r in rows})} missing answers {sum(r["llm"]=="MISSING" for r in rows)}/{sum(r["llmpos"]=="MISSING" for r in rows)}')
        for k in ['llm','llmpos']: print(f'   {k:7s} {boot(rows,lambda x:sm(x,k))} per draw {[round(sm([r for r in rows if r["seed"]==s],k),2) for s in sorted({r["seed"] for r in rows})]}')
        print(f'   position - stats           {boot(rows,lambda x:sm(x,"llmpos")-sm(x,"llm"))}')
        for e in ['graphpfn','gcc','small_structural_encoder','random_sage','lr','lrpos']:
            print(f'   {e:26s} {sm(rows,e):.3f} | Opus stats - it {boot(rows,lambda x:sm(x,"llm")-sm(x,e))} | Opus stats+pos - it {boot(rows,lambda x:sm(x,"llmpos")-sm(x,e))}')
        print(f'   LR: position - stats       {boot(rows,lambda x:sm(x,"lrpos")-sm(x,"lr"))}')
print('\n===== thinking on - thinking off, same genes')
for c in 'AB':
    a,b=allrows[('on',c)],allrows[('off',c)]
    if len(a)==len(b):
        for x,z in zip(a,b): x['off']=z['llm']; x['offpos']=z['llmpos']
        print(' ',c,'stats',boot(a,lambda x:sm(x,'llm')-sm(x,'off')),'| stats+pos',boot(a,lambda x:sm(x,'llmpos')-sm(x,'offpos')))
# replication check of the co-author's seed-11 part0 prompt
k='hnode_A_seed11_part0'; f=f'{DS}/{k}.json'
if os.path.exists(f):
    mine={int(i):t.upper() for i,t in PAT.findall(json.load(open(f))['text'])}; hers={int(i):t.upper() for i,t in PAT.findall(json.load(open(f'{R}/answers_opus-4-8/{k}.json'))['result'])}
    tr_=dict(map(tuple,mJ[k]['truth'])); print(f'\nrepeat of {k}: agree with the co-author on {sum(mine.get(i)==hers.get(i) for i in tr_)}/{len(tr_)}; acc mine {np.mean([mine.get(i)==t for i,t in tr_.items()]):.2f} hers {np.mean([hers.get(i)==t for i,t in tr_.items()]):.2f}')

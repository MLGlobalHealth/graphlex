"""Joint analysis extras: thinking on minus off on the same queries, and the AB-vs-B sign test counting each gene once.
  python joint/score_joint5_extra.py <co-author joint-analysis dir>"""
import sys,random,importlib.util
sys.argv=[sys.argv[0],sys.argv[1]]
import io,contextlib
spec=importlib.util.spec_from_file_location('sj','joint/score_joint5.py'); sj=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(sj)
random.seed(1)
def rows_nodes(cfg):
    rs=[]
    for k,m in sj.man.items():
        seed,u=k.split('_'); a={c:sj.get(cfg,seed,u,c) for c in ['A','B','AB']}
        for i,(_,t) in enumerate(m['truth']):
            r={'seed':seed,'t':t,'node':m['queries'][i]}
            for c in a: r['llm_'+c]=a[c].get(i,'MISSING')
            rs.append(r)
    return rs
off,on=rows_nodes('off'),rows_nodes('on')
for c in ['A','B','AB']:
    x=[dict(seed=a['seed'],t=a['t'],on=b['llm_'+c],off=a['llm_'+c]) for a,b in zip(off,on)]
    print('on - off',c,sj.boot(x,lambda z:sj.sm(z,'on')-sj.sm(z,'off')))
for name,rs in [('off',off),('on',on)]:
    seen={};
    for r in rs: seen.setdefault(r['node'],r)
    u=list(seen.values()); w=sum(r['llm_B']!=r['t'] and r['llm_AB']==r['t'] for r in u); l=sum(r['llm_B']==r['t'] and r['llm_AB']!=r['t'] for r in u)
    import collections; cnt=collections.Counter(r['node'] for r in rs)
    print(name,'queries',len(rs),'distinct genes',len(u),'genes in >1 draw',sum(v>1 for v in cnt.values()),'| once per gene: corrected',w,'broken',l,'p=%.3g'%sj.bp(w,l))

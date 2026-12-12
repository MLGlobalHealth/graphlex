"""Per-prompt balanced accuracy for the joint analysis, five draws, Opus 4.8 with thinking off, in the
format of the paper's assets/data/joint_160_per_prompt.csv (input of make_figures.py).
  python joint/make_fig_data.py > joint/joint_160_per_prompt_5draws.csv"""
import json,re
PAT=re.compile(r"^\W*(?:Query\s*)?(\d+)\W*\s+(CLASS\d+)\b",re.I|re.M)
man=json.load(open('joint/manifest5.json'))
def bal(t,p):
    cl=sorted(set(t)); return sum(sum(b==c for a,b in zip(t,p) if a==c)/t.count(c) for c in cl)/len(cl)
print('seed,prompt,networks,method,balanced_accuracy,n_queries')
for k,m in man.items():
    seed,u=k.split('_'); t=[c for _,c in m['truth']]
    for c in ['A','B','AB']:
        fn=f'hetionet_seed{seed}_{c}' if u=='orig' else f'hetx_seed{seed}_{u}_{c}'
        a={int(i):x.upper() for i,x in PAT.findall(json.load(open(f'runs/claude-opus-4-8_effort-low_thinkoff/jt_{fn}.json'))['text'])}
        print(f'{seed},{u},{c},Opus 4.8,{bal(t,[a.get(i,"X") for i,_ in m["truth"]])},{len(t)}')
        for meth in ('logreg','nbrvote'): print(f'{seed},{u},{c},{meth},{bal(t,m["pred"][meth+"_"+c])},{len(t)}')

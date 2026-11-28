#!/usr/bin/env python3
"""Run real-model correctness checks or three-repeat performance comparisons."""
import argparse,json,pathlib,statistics,subprocess
p=argparse.ArgumentParser()
p.add_argument('--binary',default='build/haste-cli')
p.add_argument('--target',default='models/Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf')
p.add_argument('--draft',default='models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf')
p.add_argument('--output',default='results')
p.add_argument('--tokens',type=int,default=32)
p.add_argument('--benchmark',action='store_true')
p.add_argument('--quick',action='store_true')
p.add_argument('--gpu-device',choices=['metal'],default='metal')
p.add_argument('--threads',type=int,default=8)
a=p.parse_args();out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True)
prompts={'english':'The capital of France is', 'chinese':'请解释什么是二叉搜索树。', 'code':'def fibonacci(n):\n    ', 'long':('A tree has nodes and edges. Each child has one parent.\n'*80)+'Summarize the definition of a tree:'}
if a.quick:prompts={'english':prompts['english']}
modes=[('ar','cpu'),('ar',a.gpu_device),('sd-chain','cpu'),('sd-tree','cpu'),('ssd','cpu'),('haste','cpu')]
summary=[]
for label,prompt in prompts.items():
    reference=None
    for mode,device in modes:
        runs=[]
        for repeat in ([-1, 0, 1, 2] if a.benchmark else [0]):
            stem=out/f'{label}-{mode}-{device}-{repeat}'
            cmd=[a.binary,'--draft-device',a.gpu_device,'--threads',str(a.threads),'--mode',mode,'--target-device',device,'--target',a.target,'--draft',a.draft,'--prompt',prompt,'--tokens',str(a.tokens),'--json',str(stem)+'.json']
            if not a.benchmark and mode=='sd-tree':cmd+=['--self-check']
            print('RUN',stem,flush=True)
            with open(str(stem)+'.txt','w') as text,open(str(stem)+'.log','w') as log:subprocess.run(cmd,stdout=text,stderr=log,check=True)
            r=json.loads(pathlib.Path(str(stem)+'.json').read_text())
            if repeat == -1:
                continue  # Full-input warmup, excluded from summary.
            runs.append(r)
            if mode=='ar' and device=='cpu':reference=r['output_tokens']
            elif device=='cpu' and r['output_tokens']!=reference:
                actual=r['output_tokens'];idx=next((i for i,(x,y) in enumerate(zip(actual,reference)) if x!=y),min(len(actual),len(reference)))
                failure={'first_mismatch':idx,'expected':reference,'actual':actual,'rounds':r['rounds']}
                pathlib.Path(str(stem)+'.mismatch.json').write_text(json.dumps(failure,indent=2))
                raise SystemExit(f'Token mismatch at {idx}; see {stem}.mismatch.json')
        summary.append({'prompt':label,'mode':mode,'device':device,'median_tokens_per_second':statistics.median(r['decode_tokens_per_second'] for r in runs),'median_overlap_ms':statistics.median(r['overlap_ms'] for r in runs),'diagnostic':not a.benchmark and mode=='sd-tree','runs':len(runs)})
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
if not any(x['median_overlap_ms']>0 for x in summary if x['mode']=='haste'):raise SystemExit('No measured haste overlap; investigate timeline')

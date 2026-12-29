#!/usr/bin/env python3
"""Verify quantitative report claims against archived run and research sources."""
from __future__ import annotations
import hashlib, json, math, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/tmp/tmt3_swarm_wt/s5-data')
UPSTREAM = DATA / 'upstream'
TEX = ROOT / 'docs/paper/tmt3_phase35_5_report.tex'
TOL = 1e-3

def source_files(): return {p.name:p for p in DATA.rglob('*.json')}
def get_path(value, dotted):
    for key in dotted.split('.'):
        if isinstance(value,dict) and key in value: value=value[key]
        else: raise KeyError(f'missing JSON path {dotted!r} at {key!r}')
    return value
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def slot_delta(path, slot):
    z=np.load(path); pieces=[]
    for akey in z.files:
        if not akey.endswith('_A'): continue
        bkey=akey[:-2]+'_B'
        if bkey in z.files:
            a,b=z[akey],z[bkey]
            if a.ndim==3 and b.ndim==3 and slot<a.shape[0] and slot<b.shape[0]: pieces.append((b[slot].astype(np.float64)@a[slot].astype(np.float64)).ravel())
    if not pieces: raise ValueError(f'no compatible LoRA factors for slot {slot} in {path}')
    return np.concatenate(pieces)
def near(observed,claimed,tol,label,failures):
    if not math.isfinite(observed) or abs(observed-claimed)>tol: failures.append(f'{label}: report={claimed}, source={observed}, tolerance={tol}')
def main():
    text=TEX.read_text(); files=source_files(); failures=[]; checks=0
    # Original report checks: every bpb/SE, elapsed, BWT, parameter count and cosine macro.
    for filename,dotted,raw in re.findall(r'\\vnum\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}',text):
        checks+=1
        try: near(float(get_path(json.loads(files[filename].read_text()),dotted)),float(raw.replace(',','')),TOL,f'{filename}:{dotted}',failures)
        except Exception as exc: failures.append(f'{filename}:{dotted}: {exc}')
    pair=[DATA/'adr0006_gap_to_joint/adapters/CL_frozen_s0/adapter.npz',DATA/'phase5_o1_reserve_het/CL_rsv_s0/adapter.npz']
    for slot,raw in re.findall(r'\\vcos\{([0-3])\}\{([^}]+)\}',text):
        checks+=1; slot=int(slot)
        try:
            x,y=slot_delta(pair[0],slot),slot_delta(pair[1],slot)
            if x.shape!=y.shape: raise ValueError(f'shape mismatch {x.shape}/{y.shape}')
            near(float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))),float(raw),TOL,f'slot {slot} ΔW cosine',failures)
        except Exception as exc: failures.append(f'slot {slot} ΔW cosine: {exc}')
    # New CPU claims, all read from the exact upstream S1 benchmark file.
    cpu_path=UPSTREAM/'pr44_47_cpu_parity_2026-12-29.json'; cpu=json.loads(cpu_path.read_text())
    for dotted,raw in re.findall(r'\\vbench\{([^}]+)\}\{([^}]+)\}',text):
        checks+=1
        aliases={'ab_eval.base.median_s':'ab_eval.base.median_s','ab_eval.opt.median_s':'ab_eval.opt.median_s','ab_eval.speedup':'ab_eval.speedup',
                 't0_cache.cold_s':'t0_cache.cold_s','t0_cache.warm_s':'t0_cache.warm_s','t0_cache.speedup':'t0_cache.speedup',
                 'ce_ngram_cache.base_s':('micro_benchmarks','bench_ce_ngram_cache.py','base_s'),'ce_ngram_cache.opt_s':('micro_benchmarks','bench_ce_ngram_cache.py','opt_s'),'ce_ngram_cache.speedup':('micro_benchmarks','bench_ce_ngram_cache.py','speedup'),
                 'eval_token_reuse.base_s':('micro_benchmarks','bench_eval_token_reuse.py','base_s'),'eval_token_reuse.opt_s':('micro_benchmarks','bench_eval_token_reuse.py','opt_s'),'eval_token_reuse.speedup':('micro_benchmarks','bench_eval_token_reuse.py','speedup'),
                 'ab_eval.parity_deltas.per_set_bpb_max_abs':'ab_eval.parity_deltas.per_set_bpb_max_abs'}
        try:
            path=aliases[dotted]
            observed=get_path(cpu,path) if isinstance(path,str) else cpu[path[0]][path[1]][path[2]]
            near(float(observed),float(raw),5e-4,f'CPU {dotted}',failures)
        except Exception as exc: failures.append(f'CPU {dotted}: {exc}')
    # E49 claims are checked against the verified figure manifest.
    manifest=json.loads((ROOT/'docs/figures/figure_manifest.json').read_text())
    e49=manifest['e49_byte_embedding']
    mapping={'0x7b-0x0d':e49['pairwise_cosines']['0x7b-0x0d'],'0x7b-0x09':e49['pairwise_cosines']['0x7b-0x09'],'0x09-0x0d':e49['pairwise_cosines']['0x09-0x0d'],**e49['global_off_diagonal_cosine']}
    for key,raw in re.findall(r'\\veclaim\{([^}]+)\}\{([^}]+)\}',text):
        checks+=1
        if key not in mapping: failures.append(f'E49 unknown claim key {key}'); continue
        near(float(mapping[key]),float(raw),5e-7,f'E49 {key}',failures)
    fig=next((f for f in manifest['figures'] if f['path'].endswith('fig5_pr44_47_runtime.png')),None)
    checks+=1
    if not fig: failures.append('fig5_pr44_47_runtime.png absent from figure manifest')
    else:
        p=ROOT/'docs/figures/fig5_pr44_47_runtime.png'
        if sha(p)!=fig['sha256'] or p.stat().st_size!=fig['size_bytes']: failures.append('fig5 manifest hash/size mismatch')
        if fig['status']!='VERIFIED_FULL': failures.append('fig5 manifest status is not VERIFIED_FULL')
    checks+=1
    src=next((x for x in manifest['sources'] if x.get('origin','').endswith('pr44_47_cpu_parity_2026-12-29.json')),None)
    if not src or src.get('sha256')!=sha(cpu_path): failures.append('CPU source JSON SHA-256 mismatch in figure manifest')
    # Every cited record must match all exact metadata fields and be HTTP 200.
    papers=json.loads((UPSTREAM/'verified_papers.json').read_text())['papers']
    cited=re.findall(r'\\item\[([^]]+ API \(\d+\))\] ([^\n]+)',text)
    checks+=1
    if not 15<=len(cited)<=20: failures.append(f'citation count {len(cited)} is outside 15–20')
    source_labels={'arxiv':'arXiv','aclanthology':'ACL Anthology','openalex':'OpenAlex','semantic_scholar':'Semantic Scholar'}
    counts={v:0 for v in source_labels.values()}
    for label,line in cited:
        checks+=1
        source=next((k for k,v in source_labels.items() if label.startswith(v+' API')),None)
        match=next((p for p in papers if source and p.get('api_source')==source and p.get('url') in line),None)
        if not match: failures.append(f'citation source/URL not found in corpus: {label}'); continue
        counts[source_labels[source]]+=1
        authors='; '.join(match['authors'])
        fields=[str(match['year']),match['title'],authors,match['source_id'],source_labels[source],match['url']]
        combined=(label+' '+line).replace(r'\k{e}','ę').replace(r'\allowbreak','')
        for field in fields:
            found=field in combined
            if field==match['source_id']: found=field in ''.join(combined.split())
            if not found: failures.append(f'citation metadata mismatch ({source}): missing {field!r}')
        if match.get('http_status')!=200: failures.append(f'citation is not HTTP 200: {match["source_id"]}')
    if set(counts.values())=={0} or any(v==0 for v in counts.values()): failures.append(f'citation source coverage incomplete: {counts}')
    # Final preprint closeout: source files were extracted from these exact refs.
    final=DATA/'upstream_final'
    upstream_specs={
        'fuzz_mutation_report_2026-12-29.md':('wip/swarm-s3-fuzz-evals','2ca9838fcc54ab077695dc3b939817b23c2e6af4'),
        'fuzz_mutation_report_round2_2026-12-29.md':('wip/swarm-s3-refill-core-train','a87c887d9da73b3ed39a7e7cef60f5f6e7d98a6e'),
        'fuzz_mutation_report_round3_2026-12-29.md':('wip/swarm-s3-refill-core-train','a87c887d9da73b3ed39a7e7cef60f5f6e7d98a6e'),
        'idea_portfolio_2026-12-29.md':('wip/swarm-s4-research','16093c2fa96ef70440cf5124d32dbc3eb28eda60'),
        'prereg_top5_2026-12-29.md':('wip/swarm-s4-research','16093c2fa96ef70440cf5124d32dbc3eb28eda60'),
    }
    for filename,(branch,commit) in upstream_specs.items():
        checks+=1; p=final/filename
        expected=f'origin/{branch}@{commit}:'
        src=next((x for x in manifest['sources'] if x.get('origin','').startswith(expected) and x.get('path','').endswith(filename)),None)
        if not p.is_file() or not src or src.get('sha256')!=sha(p): failures.append(f'{filename}: exact upstream source/hash missing')
    # Parse and validate every Round 1–3 per-module killed count used in Figure 6.
    module_expect={
        'router.py':(13,15),'package.py':(10,15),'ce_ruler.py':(10,14),'t0_cache.py':(12,15),
        'experts.py':(11,15),'cl/data.py':(0,9),'cl/eval.py':(4,15),'serving.py':(10,15),
        'lora.py':(9,15),'cl_ruler.py':(10,15),'retrieval.py':(13,15),'contamination.py':(15,15),
    }
    parsed={}
    round_files=[('fuzz_mutation_report_2026-12-29.md',1),('fuzz_mutation_report_round2_2026-12-29.md',2),('fuzz_mutation_report_round3_2026-12-29.md',3)]
    for filename,round_no in round_files:
        for line in (final/filename).read_text().splitlines():
            if not line.startswith('|') or '---' in line: continue
            cells=[x.strip().strip('`') for x in line.strip('|').split('|')]
            if not cells: continue
            module=next((m for m in module_expect if cells[0].endswith(m)),None)
            if not module or len(cells)<5 or cells[1]!='15' or (round_no==2 and len(cells)<10): continue
            try:
                if round_no==1: base=int(cells[2].split('/')[0]); post=int(cells[4].split('/')[0])
                elif round_no==2: base=int(cells[2]); post=int(cells[8])
                else:
                    b,p=re.search(r'(\d+)\s*→\s*(\d+)',cells[2]).groups(); base,post=int(b),int(p)
                parsed[module]=(base,post)
            except Exception as exc: failures.append(f'{filename}:{module}: cannot parse killed counts ({exc})')
    for module,expected in module_expect.items():
        checks+=2
        if parsed.get(module)!=expected: failures.append(f'AST {module}: source={parsed.get(module)}, figure={expected}')
    checks+=3
    totals=(sum(x[0] for x in parsed.values()),sum(x[1] for x in parsed.values()),len(parsed)*15)
    if totals!=(117,173,180): failures.append(f'AST cumulative totals mismatch: {totals}')
    # Six milestone facts: require exact source phrases, and paper/corpus values.
    def require_phrase(filename,phrase,label):
        nonlocal checks
        checks+=1
        if phrase not in (final/filename).read_text(): failures.append(f'{label}: source phrase missing: {phrase}')
    for phrase in ('17/17 FIX_VERIFIED','16 CONFIRMED_REAL','1 PARTIAL','1 ALREADY_FIXED','0 FALSE_POSITIVE','0 FIX_INCOMPLETE'):
        require_phrase('issue_verification_report_2026-12-29.md',phrase,'V1-R4')
    for phrase in ('1,063','regressions','4 failures + 5 setup errors','exit 0','3ff68a8'):
        require_phrase('pr_integration_matrix_2026-12-29.md',phrase,'S2-12')
    for phrase in ('9/9','18 passed, 0 failed, 0 skipped','86 passed','26 passed','82 collected','0.0','4027 MiB'):
        require_phrase('rima_mx150_verification_2026-12-29.md',phrase,'S1-RIMA')
    for phrase in ('+0.2486 ± 0.0989','+1.1350 ± 0.8650','-0.0941','0.4182','0.5123','-0.581 ± 0.505','0.999848','L=64','0.943','L=1024','0.961'):
        require_phrase('idea_portfolio_2026-12-29.md',phrase,'S4')
    for phrase in ('34.00 CU','18.00 CU','187.61 CU','205.61 CU','TOTAL_INVALID_FLAGS=0'):
        require_phrase('prereg_top5_2026-12-29.md',phrase,'S4')
    checks+=1
    verified_count=len(json.loads((final/'verified_papers.json').read_text()).get('papers',[]))
    if verified_count!=144: failures.append(f'S4 verified-paper corpus count={verified_count}, expected 144')
    for phrase in ('None found','configs/example.yaml','PASS'):
        require_phrase('manifest_and_config_audit_2026-12-29.md' if phrase!='Four proposed append-only' else 'proposed_results_and_adr0019_sync_2026-12-29.md',phrase,'S6-03')
    require_phrase('proposed_results_and_adr0019_sync_2026-12-29.md','Proposed append-only `RESULTS.md` candidate rows','S6-03')
    # Figure 6 dimensions, byte count, digest, and status are computed from the PNG.
    checks+=1
    fig6=next((f for f in manifest['figures'] if f.get('path','').endswith('fig6_swarm_verification_and_falsification.png')),None)
    p6=ROOT/'docs/figures/fig6_swarm_verification_and_falsification.png'
    if not fig6 or not p6.is_file(): failures.append('fig6 absent from manifest or filesystem')
    else:
        from PIL import Image
        with Image.open(p6) as im: dims=list(im.size)
        if fig6.get('dimensions_px')!=dims or fig6.get('size_bytes')!=p6.stat().st_size or fig6.get('sha256')!=sha(p6) or fig6.get('status')!='VERIFIED_FULL':
            failures.append('fig6 manifest metadata mismatch')
    if failures:
        print(f'FAIL: {checks-len(failures)}/{checks} checks passed; {len(failures)} failed')
        for failure in failures: print('  MISMATCH:',failure)
        return 1
    print(f'PASS: {checks}/{checks} checks passed; citations={len(cited)} by source={counts}')
    return 0
if __name__=='__main__': sys.exit(main())

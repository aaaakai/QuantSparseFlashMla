"""Validate the measured grid and draw the end-to-end comparison figures."""
import argparse
import itertools
import json
import math
from functools import lru_cache
import csv
from datetime import date
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D

BATCH=range(1,21)
QUERY=(1024,4096,8192)
MODEL_S2=(1024,10240,102400,1048576)
FINE_S2=range(1024,131073,1024)
DECODE_S2=sorted({2**i for i in range(10,21)} | set(MODEL_S2))
MODES=('eager','graph','cann_eager','cann_graph')
CASES={
    'prefill': list(itertools.product(BATCH,QUERY,MODEL_S2)),
    'fine_prefill': list(itertools.product((1,),QUERY,FINE_S2)),
    'decode': list(itertools.product(BATCH,(6,),DECODE_S2)),
}
STYLES={
    'eager': ('QSMLA eager','#419a84','-',None),
    'graph': ('QSMLA ACL Graph','#084f61',(0,(4,2)),'o'),
    'cann_eager': ('AscendC eager','#dd9c48','-',None),
    'cann_graph': ('AscendC ACL Graph','#983d20',(0,(4,2)),'s'),
}
INK='#192e3e'
GRAY='#4f626e'

@lru_cache(maxsize=None)
def effective_pairs(b,n,k):
    return b*sum(min(128,v)+min(2048,v) for v in (max(0,k-n+offset+1) for offset in range(n)))


def load_grid(root,name):
    expected=CASES[name]
    paths=sorted((root/'raw').glob('prefill_part*.jsonl')) if name=='prefill' else [root/'raw'/f'{name}.jsonl']
    assert len(paths)==(4 if name=='prefill' else 1),paths
    lookup={}
    move_file=root/'raw/recovery/applied.json'
    moved={(x['group'],tuple(x['case'])):x['card'] for x in json.loads(move_file.read_text())} if move_file.exists() else {}
    cards={}
    for part,path in enumerate(paths):
        cards[part]=int((root/'logs'/'claims'/path.stem/'card').read_text().strip())
    for part,path in enumerate(paths):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            case=tuple(row['case']);version=row['version'];key=(case,version)
            assert key not in lookup and version in MODES,(name,key)
            assert row['valid'] and len(row['us'])==7 and all(math.isfinite(t) and t>0 for t in row['us']),key
            assert row['median_us']==median(row['us']),key
            b,n,k=case
            assert row['pairs']==effective_pairs(b,n,k),key
            dim=512 if version.startswith('cann') else 576
            expected_mfu=100*row['pairs']*128*(dim+512)/(432e6*row['median_us'])
            assert math.isclose(row['mfu'],expected_mfu,rel_tol=1e-12),key
            assert len(row['relative_l2'])==len({0,max(0,n-k),b*n//2,b*n-1}) and all(0<=v<.025 for v in row['relative_l2']),key
            target_card=moved.get((name,case),cards[part])
            assert row['card']==target_card,(key,row['card'],target_card)
            lookup[key]=row
    assert set(lookup)==set(itertools.product(expected,MODES)),(name,len(lookup))
    for i,case in enumerate(expected):
        ids={lookup[case,v]['card'] for v in MODES}
        assert len(ids)==1,(case,ids)
        if name=='prefill':assert ids=={moved.get((name,case),cards[(i//12+i%12)%4])},case
    rechecks=root/'recheck'/f'{name}.jsonl'
    if rechecks.is_file():
        by_case={}
        for line in rechecks.read_text().splitlines():
            r=json.loads(line)
            c=tuple(r['case'])
            by_case.setdefault(c,{})
            assert r['version'] not in by_case[c]
            by_case[c][r['version']]=r
        for c,rows in by_case.items():
            assert c in expected and set(rows)==set(MODES)
            assert len({r['card'] for r in rows.values()})==1
            for version,r in rows.items():
                orig=lookup[c,version]
                assert r['valid'] and r['pairs']==orig['pairs'] and len(r['us'])==7
                assert all(math.isfinite(t) and t>0 for t in r['us']) and median(r['us'])==r['median_us']
                assert len(r['relative_l2'])==len(orig['relative_l2']) and all(0<=v<.025 for v in r['relative_l2'])
                assert math.isclose(r['mfu']*r['median_us'],orig['mfu']*orig['median_us'],rel_tol=1.e-12)
                lookup[c,version]=r
    return lookup


def compare(lookup,cases):
    output={}
    for ours,theirs in [('eager','cann_eager'),('graph','cann_graph')]:
        ratios=[lookup[c,theirs]['median_us']/lookup[c,ours]['median_us'] for c in cases]
        output[ours]=dict(qsmla_faster=sum(x>1 for x in ratios),cann_faster=sum(x<1 for x in ratios),
                          ties=sum(x==1 for x in ratios),median_speedup=median(ratios),n=len(ratios))
    return output


def summarize(grids):
    summary={}
    for name,lookup in grids.items():
        cases=CASES[name]
        peaks={}
        for version in MODES:
            r=max((lookup[c,version] for c in cases),key=lambda r:r['mfu'])
            peaks[version]={k:r[k] for k in ('case','card','mfu','median_us')}
        summary[name]=dict(count=len(cases),records=len(lookup),comparisons=compare(lookup,cases),peaks=peaks,
            max_sampled_l2=max(max(r['relative_l2']) for r in lookup.values()))
    shape_set=set().union(*(set(v) for v in CASES.values()))
    summary['distinct_shapes']=len(shape_set)
    summary['measured_records']=sum(len(g) for g in grids.values())
    summary['timed_calls']=7*summary['measured_records']
    summary['prefill_by_s2']={s:compare(grids['prefill'],[c for c in CASES['prefill'] if c[2]==s]) for s in MODEL_S2}
    summary['prefill_b15_1m']=[dict(s1=s,card=grids['prefill'][(15,s,1048576),'graph']['card'],
        modes={v:{k:grids['prefill'][(15,s,1048576),v][k] for k in ('median_us','mfu')} for v in MODES}) for s in QUERY]
    assert len(shape_set)==875 and summary['measured_records']==3536
    summary['model_eager_cann_wins']=[dict(case=list(c),card=grids['prefill'][c,'eager']['card'],
        qsmla_us=grids['prefill'][c,'eager']['median_us'],ascendc_us=grids['prefill'][c,'cann_eager']['median_us'])
        for c in CASES['prefill'] if grids['prefill'][c,'eager']['median_us']>grids['prefill'][c,'cann_eager']['median_us']]
    return summary


def set_style():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ('Noto Sans CJK SC','Noto Sans CJK JP','WenQuanYi Zen Hei','Microsoft YaHei') if f in fonts),None)
    if not font: raise RuntimeError('需要中文绘图字体')
    plt.rcParams.update({'font.family':['DejaVu Sans',font], 'axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#b5c0c6','axes.labelcolor':GRAY,'xtick.color':GRAY,
        'ytick.color':GRAY,'axes.facecolor':'white','figure.facecolor':'white','font.size':10})


def field(row,metric,divisor=1000.):
    return row['mfu'] if metric=='mfu' else row['median_us']/divisor


def lines(ax,lookup,cases,xvals,metric,divisor=1000.):
    for j,v in enumerate(MODES):
        _,color,ls,marker=STYLES[v]
        values=[field(lookup[c,v],metric,divisor) for c in cases]
        ax.plot(xvals,values,color=color,ls=ls,lw=1.75 if marker else 2.05,marker=marker,
                ms=2.7,markerfacecolor='white',markeredgewidth=.85,
                markevery=(0 if j==1 else 2, 12 if len(cases)>30 else 5) if marker else None,zorder=2 if marker else 1)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dbe2e6',linewidth=.7)
    ax.tick_params(length=0,labelsize=8,pad=3)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4,min_n_ticks=3))
    ax.margins(x=.015,y=.09);ax.set_ylim(bottom=0)


def head(fig,title,description):
    fig.text(.056,.962,title,fontweight='bold',fontsize=20,color=INK,ha='left',va='top')
    fig.text(.056,.922,description,fontsize=10.5,color=GRAY,ha='left',va='top')
    handles=[]
    for name,color,style,marker in STYLES.values():
        handles.append(Line2D([0],[0],label=name,color=color,ls=style,lw=2.3,marker=marker,markersize=4,markerfacecolor='white'))
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.981,.965),ncol=2,columnspacing=2,
               handlelength=3.2,frameon=False,fontsize=10.5,labelcolor=INK)


def footer(fig, stamp):
    fig.text(.056,.023,(f'{stamp}   ·   ' if stamp else '') + '每点预热 2 次，再取 7 次同步调用耗时的中位数。ACL Graph 计回放。QSMLA QK 维度为 576，AscendC 为 512，各按自身有效计算量计算 MFU。',
             fontsize=9.1,color=GRAY,va='bottom')


def plot_prefill(out,grids,metric,stamp):
    fig=plt.figure(figsize=(16.8,12.6))
    mfu=metric=='mfu';label='MFU (%)' if mfu else '耗时 (ms)'
    ceiling=max(100,10*math.ceil(max(row['mfu'] for g in ('prefill','fine_prefill') for row in grids[g].values())/10))
    head(fig,'QSMLA · Decode 优化版 · Prefill 端到端'+(' MFU' if mfu else '耗时'),
         '模型网格覆盖 B = 1–20、三档 S1 和四档 S2。下排为 B = 1，S2 每 1,024 token 取一点。')
    layout=fig.add_gridspec(2,1,top=.858,bottom=.091,left=.071,right=.981,height_ratios=[3.1,1.0],hspace=.36)
    main=layout[0].subgridspec(3,4,wspace=.24,hspace=.36)
    for i,s in enumerate(QUERY):
        for j,k in enumerate(MODEL_S2):
            ax=fig.add_subplot(main[i,j]);cases=[(b,s,k) for b in BATCH]
            lines(ax,grids['prefill'],cases,list(BATCH),metric)
            ax.set_xlim(.65,20.35);ax.set_xticks([1,5,10,15,20]);ax.set_ylim(bottom=0)
            if mfu: ax.set_ylim(0,ceiling);ax.set_yticks(range(0,ceiling+1,25))
            if i==0: ax.set_title(f'S2 = {k:,}',fontsize=12,fontweight='bold',color=INK,pad=7)
            if i==2: ax.set_xlabel('Batch (B)',fontsize=9,labelpad=1)
            if j==0: ax.set_ylabel(f'S1 = {s:,}\n{label}',fontsize=9.5,labelpad=8)
    fine=layout[1].subgridspec(1,3,wspace=.21)
    for j,s in enumerate(QUERY):
        ax=fig.add_subplot(fine[0,j]);cases=[(1,s,k) for k in FINE_S2]
        lines(ax,grids['fine_prefill'],cases,[k//1024 for k in FINE_S2],metric)
        ax.set_xlim(.5,128.5);ax.set_xticks([1,32,64,96,128]);ax.set_xlabel('S2 (×1024 tokens)',fontsize=10)
        if mfu: ax.set_ylim(0,ceiling);ax.set_yticks(range(0,ceiling+1,25))
        if j==0: ax.set_ylabel(label,fontsize=10)
        ax.set_title(f'B = 1   ·   S1 = {s:,}',fontsize=11,fontweight='bold',color=INK,pad=7)
    footer(fig,stamp);fig.savefig(out/f'prefill_{metric}.png',dpi=150);plt.close(fig)


def plot_decode(out,lookup,metric,stamp):
    mfu=metric=='mfu';label='MFU (%)' if mfu else '耗时 (µs)'
    fig=plt.figure(figsize=(16.8,9.7))
    head(fig,'QSMLA · Decode 优化版 · Decode 端到端'+(' MFU' if mfu else '耗时'),
         'S1 = 6，B = 1–20。S2 从 1,024 逐档翻倍到 1,048,576，并含模型的 10,240 和 102,400 两档。')
    layout=fig.add_gridspec(3,1,top=.835,bottom=.105,left=.068,right=.979,hspace=.41)
    groups=(DECODE_S2[:5],DECODE_S2[5:9],DECODE_S2[9:])
    limit=math.ceil(1.05*max(r['mfu'] for r in lookup.values())/5)*5
    for row,group in enumerate(groups):
        band=layout[row].subgridspec(1,len(group),wspace=.23)
        for col,k in enumerate(group):
            ax=fig.add_subplot(band[0,col]);cases=[(b,6,k) for b in BATCH]
            lines(ax,lookup,cases,list(BATCH),metric,divisor=1.)
            ax.set_xlim(.65,20.35);ax.set_xticks([1,5,10,15,20])
            if mfu:ax.set_ylim(0,limit)
            if col==0:ax.set_ylabel(label,fontsize=10,labelpad=6)
            if row==2:ax.set_xlabel('Batch (B)',fontsize=9,labelpad=2)
            ax.set_title(f'S2 = {k:,}',fontsize=11.5,fontweight='bold',color=INK,pad=6)
    footer(fig,stamp);fig.savefig(out/f'decode_{metric}.png',dpi=150);plt.close(fig)


def main(root, stamp):
    grids={name:load_grid(root,name) for name in CASES}
    summary=summarize(grids);out=root/'figures';out.mkdir(exist_ok=True)
    with (root/'measurements.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['grid','B','S1','S2','mode','card','median_us','MFU_pct','valid_pairs','max_sampled_relative_L2',*[f'rep_{i+1}_us' for i in range(7)]])
        for name,grid in grids.items():
            for c in CASES[name]:
                for mode in MODES:
                    r=grid[c,mode]
                    writer.writerow([name,*c,mode,r['card'],r['median_us'],r['mfu'],r['pairs'],max(r['relative_l2']),*r['us']])
    summary['decode_by_s2']={k:compare(grids['decode'],[c for c in CASES['decode'] if c[2]==k]) for k in DECODE_S2}
    summary['one_million']={}
    for name in ('decode','prefill'):
        summary['one_million'][name]=[
            {'case':list(c),'card':grids[name][c,'eager']['card'],
             'modes':{v:{field:grids[name][c,v][field] for field in ('mfu','median_us')} for v in MODES}}
            for c in CASES[name] if c[-1]==1048576]
    draw(grids, out, stamp)
    (root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')

def read_measurements(path):
    grids = {name: {} for name in CASES}
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            group, mode = row['grid'], row['mode']
            case = tuple(int(row[k]) for k in ('B', 'S1', 'S2'))
            samples = [float(row[f'rep_{i}_us']) for i in range(1, 8)]
            elapsed = float(row['median_us'])
            pairs = int(row['valid_pairs'])
            mfu = float(row['MFU_pct'])
            dim = 512 if mode.startswith('cann_') else 576
            check_mfu = 100 * pairs * 128 * (dim + 512) / (432e6 * elapsed)
            if (mode not in MODES or (case, mode) in grids[group]
                    or not all(math.isfinite(x) and x > 0 for x in samples)
                    or elapsed != median(samples) or pairs != effective_pairs(*case)
                    or not math.isclose(mfu, check_mfu, rel_tol=1e-12)):
                raise ValueError(f'Invalid measurement: {group}, {case}, {mode}')
            grids[group][case, mode] = {'median_us': elapsed, 'mfu': mfu, 'card': int(row['card'])}
    for group, cases in CASES.items():
        if set(grids[group]) != set(itertools.product(cases, MODES)):
            raise ValueError(f'Incomplete grid: {group}')
        for case in cases:
            if len({grids[group][case, mode]['card'] for mode in MODES}) != 1:
                raise ValueError(f'Modes measured on different cards: {group}, {case}')
    return grids


def draw(grids, out, stamp):
    out.mkdir(exist_ok=True, parents=True)
    set_style()
    for metric in ('mfu', 'latency'):
        plot_prefill(out, grids, metric, stamp)
        plot_decode(out, grids['decode'], metric, stamp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='sweep output directory or final measurements.csv')
    parser.add_argument('--figures', type=Path, help='output folder when reading a CSV')
    parser.add_argument('--date', type=date.fromisoformat, help='sample date printed on the figures (YYYY-MM-DD)')
    args = parser.parse_args()
    if args.source.is_file():
        draw(read_measurements(args.source), args.figures or args.source.parent / 'figures', args.date)
    elif args.source.is_dir() and args.figures is None:
        main(args.source, args.date or date.today())
    else:
        parser.error('Specify a sweep directory, or a measurements.csv with an optional --figures directory')

"""Plot the distribution of same-card speed ratios in a compare_model_grid report."""
import argparse
import gzip
import json
from pathlib import Path


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with gzip.open(report / 'pairs.jsonl.gz', 'rt', encoding='utf-8') as stream:
        pairs = [json.loads(line) for line in stream]
    groups = [ ('prefill', 'Prefill', '#14675e'), ('fine_prefill', 'Prefill, B=1 fine grid', '#3984b4'),
               ('decode', 'Decode', '#bc552a') ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, constrained_layout=True)
    for ax, mode, title in zip(axes, ('eager', 'graph'), ('Eager', 'ACL Graph')):
        for group, label, color in groups:
            ratios = sorted(r['old_us']/r['new_us'] for r in pairs if r['grid']==group and r['mode']==mode)
            ax.plot([100*(i+.5)/len(ratios) for i in range(len(ratios))],ratios,color=color,label=label,lw=2)
        ax.axhline(1, color='#404040', lw=1, ls='--')
        ax.set(title=title,xlabel='Percentile within each grid',xlim=(0,100))
        ax.grid(axis='y',alpha=.19)
        ax.spines[['top','right']].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylabel('Speed relative to the old interface')
    axes[0].legend(loc='upper left',fontsize=8,frameon=False)
    fig.savefig(report/'grid_recovery.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    plot(parser.parse_args().report)

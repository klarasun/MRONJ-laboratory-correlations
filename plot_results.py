"""MRONJ manuscript: two final figures from existing analysis summaries.

Run: python plot_results.py
Optional: --summary-dir PATH --output PATH --min-abs-r 0.30
Requires only numpy and matplotlib; no raw workbook or model fitting.
Outputs exactly two figures, each as vector PDF and 600-dpi PNG.
"""
from __future__ import annotations
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

BLUE, ORANGE = '#386A96', '#B85C38'
INK, GRAY = '#25313B', '#7C8791'
ALPHA = .05
DOMAINS = [
    ('Inflammation', ('WBC', 'NEUT#', 'LYM%', 'MONO%'), '#C86D68'),
    ('Nutrition', ('ALB', 'PA', 'GLB'), '#719C81'),
    ('Hematopoiesis', ('HGB', 'RBC', 'MCV', 'RDW-CV'), '#997DAF'),
    ('Coagulation', ('PT', 'APTT', 'FIB', 'PLT'), '#B99753'),
    ('Hepatic', ('ALT', 'AST', 'GGT', 'TBIL'), '#6A8DB8'),
    ('Renal/metabolic', ('CREA', 'UREA', 'UA', 'GLU'), '#509CA1'),
]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': GRAY,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white'})


def read_reports(root):
    specs = [('experiment_inference_summary.json', 'PASS_DIFFERENTIAL_NETWORK_INFERENCE'),
             ('experiment_characterization_summary.json', 'PASS_CLINICAL_CHARACTERIZATION')]
    reports = []
    for name, status in specs:
        with (root / name).open(encoding='utf-8') as f:
            d = json.load(f)
        if d['status'] != status or d.get('reduced_bootstrap_warning', False):
            raise ValueError(f'{name}: final full-run results required')
        reports.append(d)
    a, c = reports
    for key in ('workbook_sha256', 'stage_counts', 'binary_counts', 'n_eligible'):
        if a[key] != c[key]:
            raise ValueError(f'Inconsistent reports: {key}')
    p = a['analyses']['Pearson']
    names = [v for _, labs, _ in DOMAINS for v in labs]
    if p['lab_names'] != names or p['n_edges'] != 253 or p['bootstrap_replicates'] != 9999:
        raise ValueError('Unexpected primary network analysis')
    if p['class_counts'] != [a['binary_counts']['0'], a['binary_counts']['1']]:
        raise ValueError('Inconsistent class counts')
    edges = {}
    for e in p['edges']:
        key = frozenset(e['edge'])
        if len(key) != 2 or key in edges or not key.issubset(names):
            raise ValueError(f'Invalid or duplicate edge: {e["edge"]}')
        r0, r1, delta = [e[k] for k in ('rho_nonsevere', 'rho_severe', 'difference')]
        if not np.isfinite([r0, r1, delta]).all() or max(abs(r0), abs(r1)) > 1+1e-10 or not np.isclose(r1-r0, delta, atol=1e-10, rtol=0):
            raise ValueError(f'Invalid correlation: {e["edge"]}')
        if not 0 <= e['p_fwer_maxT'] <= 1:
            raise ValueError('Invalid adjusted P value')
        edges[key] = e
    if set(edges) != {frozenset(pair) for pair in combinations(names, 2)}:
        raise ValueError('Incomplete correlation matrices')
    singles, pairs = {}, {}
    for rows, lookup, size in [(c['adjusted_single_lab'], singles, 1), (c['interaction_primary'], pairs, 2)]:
        for row in rows:
            key = frozenset(row['labs'])
            if len(key) != size or key in lookup or not key.issubset(names):
                raise ValueError('Invalid or duplicated regression result')
            if row['status'] != 'PASS':
                raise ValueError(f'Non-estimable primary model: {row["labs"]}')
            eff = row['effect']; lo, hi = eff['OR_ci95']; v = eff['OR']
            if not np.isfinite([lo, hi, v, row['p_holm']]).all() or not 0 < lo <= v <= hi or not 0 <= row['p_holm'] <= 1:
                raise ValueError('Invalid odds ratio, interval, or P value')
            lookup[key] = row
    candidates = [tuple(x) for x in c['settings']['candidate_pairs']]
    if len(candidates) != 8 or set(pairs) != {frozenset(x) for x in candidates} or len(singles) != 23:
        raise ValueError('Unexpected characterization results')
    return p, edges, singles, pairs, candidates


def save(fig, output, stem):
    for ext in ('pdf', 'png'):
        dest = output / f'{stem}.{ext}'
        fig.savefig(dest, dpi=600, bbox_inches='tight', pad_inches=.07)
        print(f'Saved {dest.resolve()}')
    plt.close(fig)


def network_layout():
    # Fixed, domain-based layout, independent of group-specific correlations.
    centers = [(-1.93, 1.25), (0, 2.02), (1.93, 1.25),
               (1.93, -1.25), (0, -2.02), (-1.93, -1.25)]
    positions = {}
    for (_, labs, _), (cx, cy) in zip(DOMAINS, centers):
        offsets = [(-.41, .23), (.41, .23), (-.41, -.25), (.41, -.25)]
        if len(labs) == 3:
            offsets = [(-.41, .23), (.41, .23), (0, -.25)]
        for name, (dx, dy) in zip(labs, offsets):
            positions[name] = (cx+dx, cy+dy)
    return centers, positions


def edge_width(r):
    return .30 + 2.35*abs(r)


def figure1(p, edges, output, threshold):
    # UNION screen: identical edges displayed in both panels; not a P-value filter.
    selected = [e for e in edges.values() if max(abs(e['rho_nonsevere']), abs(e['rho_severe'])) >= threshold]
    centers, pos = network_layout()
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 5.2))
    fig.subplots_adjust(left=.015, right=.985, top=.91, bottom=.11, wspace=.06)
    for ax, key, title in zip(axs, ('rho_nonsevere', 'rho_severe'),
                              (f'(a) Stage I/II (n = {p["class_counts"][0]})', f'(b) Stage III (n = {p["class_counts"][1]})')):
        ax.set(xlim=(-2.98,2.98), ylim=(-2.81,2.94), aspect='equal'); ax.axis('off')
        ax.set_title(title, loc='left', fontweight='bold', pad=4, fontsize=13)
        for (label, labs, color), (cx, cy) in zip(DOMAINS, centers):
            ax.add_patch(FancyBboxPatch((cx-.86,cy-.50),1.72,1.02, boxstyle='round,pad=.02,rounding_size=.14',
                                        fc=matplotlib.colors.to_rgba(color,.10), ec=matplotlib.colors.to_rgba(color,.68), lw=.9, zorder=0))
            ax.text(cx,cy+.65 if cy>0 else cy-.65,label,ha='center',va='center',fontsize=10.5,fontweight='bold',color=INK)
        for e in sorted(selected, key=lambda d: abs(d[key])):
            r = e[key]; x,y = zip(*(pos[name] for name in e['edge']))
            if r != 0:
                ax.plot(x,y,c=ORANGE if r>0 else BLUE,lw=edge_width(r),alpha=.29+.51*abs(r),solid_capstyle='round',zorder=1)
        for _, labs, color in DOMAINS:
            for name in labs:
                x,y = pos[name]
                ax.add_patch(FancyBboxPatch((x-.365,y-.16),.73,.32,boxstyle='round,pad=.012,rounding_size=.075',fc='white',ec=color,lw=1.05,zorder=3))
                ax.text(x,y,name,ha='center',va='center',fontsize=9.1,color=INK,zorder=4)
    handles = [Line2D([0],[0],color=ORANGE,lw=2,label='Positive correlation'), Line2D([0],[0],color=BLUE,lw=2,label='Negative correlation')]
    handles += [Line2D([0],[0],color=GRAY,lw=edge_width(r),label=f'|r| = {r:.1f}') for r in (.3,.6,.9)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=5,frameon=False,fontsize=10,handlelength=2.2,columnspacing=1.4)
    save(fig,output,'Figure1_Biomarker_association_networks')
    print(f'Figure 1: {len(selected)} common displayed edges; threshold {threshold:.2f} (descriptive).')


def pstr(p):
    return '<0.0001' if p < .0001 else f'{p:.4f}'


def setup_panel(ax, txt, labels):
    n = len(labels); y = np.arange(n)
    ax.set_ylim(n-.45,-.7); txt.set_ylim(n-.45,-.7); txt.set_xlim(0,1); txt.axis('off')
    ax.set_yticks(y,labels,fontsize=9.3); ax.tick_params(axis='y',length=0,pad=6)
    ax.spines['left'].set_visible(False); ax.spines['bottom'].set_color('#A1A9AF')
    ax.tick_params(axis='x',labelsize=9,length=3)
    for j in range(n):
        if j%2==0:
            ax.axhspan(j-.45,j+.45,color='#F4F6F7',zorder=0)
            txt.axhspan(j-.45,j+.45,color='#F4F6F7',zorder=0)
    return y


def headers(txt, items):
    for x,label in items:
        txt.text(x,1.018,label,transform=txt.transAxes,ha='center',va='bottom',fontsize=9.5,fontweight='bold')


def forest(ax, txt, rows, labels, xlabel):
    yy=setup_panel(ax,txt,labels)
    ax.axvline(1,color='#87929C',lw=1,ls=(0,(3,3)),zorder=1)
    vals=[]
    for y,row in zip(yy,rows):
        e=row['effect']; lo,hi=e['OR_ci95']; v=e['OR']; p=row['p_holm']; vals.extend((lo,hi))
        col=ORANGE if p<=ALPHA else BLUE
        ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='s',markersize=5.5,mfc=col,mec=col,ecolor=col,elinewidth=1.55,capsize=2.2,zorder=3)
        txt.text(.36,y,f'{v:.2f} ({lo:.2f}–{hi:.2f})',ha='center',va='center',fontsize=9.1)
        txt.text(.87,y,pstr(p),ha='center',va='center',fontsize=9.1,color=col if p<=ALPHA else INK,fontweight='bold' if p<=ALPHA else 'normal')
    ax.set_xscale('log'); ax.set_xlim(min(.5,min(vals)*.9),max(3,max(vals)*1.08))
    ticks=[.5,.75,1,1.5,2,3]; ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter(['0.5','0.75','1','1.5','2','3'])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel,labelpad=3)
    headers(txt,[(.36,'OR (95% CI)'),(.87,'Holm P')])


def figure2(edges, singles, pairs, candidates, output):
    # All eight exploratory candidate pairs and all six constituent biomarkers.
    labs = list(dict.fromkeys(name for pair in candidates for name in pair))
    keys = [frozenset(x) for x in candidates]
    pairlabels = ['–'.join(x) for x in candidates]
    fig = plt.figure(figsize=(7.1,7.5))
    gs = fig.add_gridspec(3,2,width_ratios=[2.20,1.35],height_ratios=[5.2,6.4,6.4],left=.19,right=.985,top=.93,bottom=.09,hspace=.37,wspace=.05)
    axs=[(fig.add_subplot(gs[i,0]),fig.add_subplot(gs[i,1])) for i in range(3)]
    titles=['(a) Individual biomarker associations','(b) Differential biomarker correlations','(c) Biomarker interaction associations']
    for (ax,_),title in zip(axs,titles):
        ax.text(-.30,1.08,title,transform=ax.transAxes,ha='left',va='bottom',fontsize=11.5,fontweight='bold')
    forest(*axs[0],[singles[frozenset((lab,))] for lab in labs],labs,'Adjusted odds ratio (per SD)')
    ax,txt=axs[1]; yy=setup_panel(ax,txt,pairlabels)
    ax.axvline(0,color='#87929C',lw=1,ls=(0,(3,3)),zorder=1)
    allr=[]
    for y,key in zip(yy,keys):
        e=edges[key]; r0=e['rho_nonsevere']; r1=e['rho_severe']; p=e['p_fwer_maxT']; allr += [r0,r1]
        ax.plot([r0,r1],[y,y],color='#9DA7B0',lw=1.5,zorder=2)
        ax.plot(r0,y,'o',ms=5.5,mfc=BLUE,mec='white',mew=.35,zorder=3)
        ax.plot(r1,y,'D',ms=5.5,mfc=ORANGE,mec='white',mew=.35,zorder=3)
        txt.text(.18,y,f'{r0:.3f}',ha='center',va='center',fontsize=9.0,color=BLUE)
        txt.text(.48,y,f'{r1:.3f}',ha='center',va='center',fontsize=9.0,color=ORANGE)
        txt.text(.84,y,pstr(p),ha='center',va='center',fontsize=9.1,fontweight='bold' if p<=ALPHA else 'normal')
    ax.set_xlim(min(-.25,min(allr)-.05),max(.75,max(allr)+.05)); ax.set_xticks([-.2,0,.2,.4,.6]); ax.set_xlabel('Covariate-adjusted Pearson correlation',labelpad=3)
    headers(txt,[(.18,'I/II r'),(.48,'III r'),(.84,'maxT P')])
    # Correlation panel uses the full-network estimates, not the pair-specific regressions.
    forest(*axs[2],[pairs[key] for key in keys],[' × '.join(x) for x in candidates],'Adjusted interaction odds ratio')
    handles=[Line2D([0],[0],marker='o',lw=0,markerfacecolor=BLUE,markeredgecolor=BLUE,label='Stage I/II'),
             Line2D([0],[0],marker='D',lw=0,markerfacecolor=ORANGE,markeredgecolor=ORANGE,label='Stage III'),
             Line2D([0],[0],marker='s',lw=0,color=ORANGE,label='Holm P ≤ 0.05 (OR panels)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.012),ncol=3,frameon=False,fontsize=9.2,handletextpad=.4,columnspacing=1.2)
    save(fig,output,'Figure2_Biomarker_statistical_evidence')
    print(f'Figure 2: {len(labs)} constituent biomarkers and all {len(candidates)} candidate pairs.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-dir',type=Path,default=Path('.'),help='Directory containing the two final JSON summaries')
    parser.add_argument('--output',type=Path,default=Path('figures'))
    parser.add_argument('--min-abs-r',type=float,default=.30,help='Common union threshold for visual display, not significance')
    # Retain compatibility with the former invocation, but the workbook is not used.
    parser.add_argument('--summary-only',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--confirm-one-row-per-patient',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not 0 < args.min_abs_r <= 1: parser.error('--min-abs-r must be in (0, 1]')
    p,edges,singles,pairs,candidates=read_reports(args.summary_dir)
    args.output.mkdir(parents=True,exist_ok=True)
    figure1(p,edges,args.output,args.min_abs_r)
    figure2(edges,singles,pairs,candidates,args.output)
    print('Completed. No statistical analyses, model fitting, or intermediate files generated.')

if __name__=='__main__': main()

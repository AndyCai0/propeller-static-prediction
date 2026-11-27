"""Scientific result plots from saved, independently reviewed CSV results."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
font = next(f.fname for f in font_manager.fontManager.ttflist if 'PingFang' in f.name)
plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                     'font.size': 12, 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False})
rows = list(csv.DictReader((HERE / 'experiment/SUMMARY.csv').open()))
index = {(r['cohort'], r['setting'], r['method'], r['target'], r['scope']): r for r in rows}


def panel(ax, cohort, methods, labels, title):
    y = np.arange(len(methods))
    for offset, target, color, label in [(-.18, 'CT', '#2878A8', '推力系数'), (.18, 'CQ', '#D98129', '扭矩系数')]:
        values = [float(index[(cohort, 'fixed', m, target, 'all')]['MAPE']) for m in methods]
        ax.barh(y + offset, values, height=.31, color=color, label=label)
        for pos, value in zip(y + offset, values):
            ax.text(value + .18, pos, f'{value:.2f}%', va='center', fontsize=11)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 22)
    ax.set_xlabel('型号等权平均相对误差，越低越好')
    ax.set_title(title, loc='left', weight='bold', pad=16)
    ax.grid(axis='x', alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower right', ncol=2)


fig, axes = plt.subplots(2, 1, figsize=(12, 11), gridspec_kw={'height_ratios': [1.25, 1]})
panel(axes[0], 'EXTENDED', ['B0', 'B1', 'B2M', 'B2D', 'B2A', 'B2ALL'],
      ['基本参数', '参数＋品牌', '参数＋品牌＋厂商设计线', '参数＋品牌＋经销商设计线',
       '参数＋品牌＋厂商用途', '参数＋品牌＋三类分类分别输入'], '1. 产品分类比较：同一批37个型号')
panel(axes[1], 'PHOTO', ['B1', 'P', 'B2ALL', 'ALLP'],
      ['参数＋品牌', '参数＋品牌＋照片局部宽度', '参数＋品牌＋三类分类分别输入',
       '参数＋品牌＋分类＋照片局部宽度'], '2. 照片比较：同一批31个型号')
fig.subplots_adjust(left=.30, right=.95, top=.94, bottom=.09, hspace=.4)
fig.text(.04, .022, '固定参数主结果；每次留出完整型号。两组样本不同，不跨图比较信息增益。\n开发资料重复使用，尚未完成新型号独立检验；照片数值是局部估计，并非完整三维模型。', fontsize=11, color='#555555')
fig.savefig(HERE / 'comparison.png', dpi=160)
fig.savefig(HERE / 'comparison.svg')
plt.close(fig)

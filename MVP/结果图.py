"""Draw comparisons from the two regression outputs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

root=Path(__file__).resolve().parent
for name in ['PingFang SC','Heiti TC','Arial Unicode MS','Noto Sans CJK SC','STHeiti']:
    try:
        font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams['font.family']=name
        break
    except ValueError:
        pass
a=pd.read_csv(root/'前程无忧/模型结果.csv').set_index('规格')
b=pd.read_csv(root/'中国招聘/结果/回归结果.csv').set_index('设定')
fig,axes=plt.subplots(2,1,figsize=(10,6.2),sharex=True)
specs=[
    ('前程无忧 · 正文提及 SQL 或 Python',a,['朴素','同城及可观测条件','双组雇主职能同样本可观测条件','双组雇主职能同样本单元FE'],['岗位','差异%','下界%','上界%']),
    ('拉勾全国 · 平台列出具体技术标签',b[b['样本'].eq('全国2017')],['未调整','加平台细分岗位类别','严格共同样本城市学历经验及细分职能','同雇主同细分职能内加经验学历'],['观察','差异百分比','下限百分比','上限百分比'])]
labels=['直接比较','调整岗位特征','可比子样本 · 调整岗位特征','同一子样本 · 雇主×职能内']
for ax,(title,df,keys,cols) in zip(axes,specs):
    ax.axvline(0,color='#887f75',linestyle='--',linewidth=1)
    ticks=[]
    for i,(key,label) in enumerate(zip(keys,labels)):
        n,est,lo,hi=df.loc[key,cols]
        c='#246f70' if i<2 else '#99562c'
        ax.errorbar(est,3-i,xerr=[[est-lo],[hi-est]],fmt='o',color=c,capsize=4,lw=1.7)
        ax.text(76,3-i,f'{est:+.1f}%',ha='right',va='center',color=c)
        ticks.append(f'{label}   n={int(n):,}')
    ax.set_yticks([3,2,1,0],ticks)
    ax.set_ylim(-.55,3.6);ax.set_xlim(-35,78)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=14,pad=9)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.14)
axes[-1].set_xlabel('招聘报价差异（%）；横线为按雇主聚类的 95% 区间')
fig.subplots_adjust(left=.34,right=.96,top=.93,bottom=.13,hspace=.52)
fig.savefig(root/'岗位比较结果.png',dpi=170,facecolor='white')

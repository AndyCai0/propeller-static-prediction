from pathlib import Path
import csv,json
HERE=Path(__file__).resolve().parent
S=list(csv.DictReader((HERE/'results/SUMMARY.csv').open()))
P=list(csv.DictReader((HERE/'results/PAIRED.csv').open()))
def get(co,m,t,scope='all',setting='main'):
 return next(x for x in S if (x['cohort'],x['method'],x['target'],x['scope'],x['setting'])==(co,m,t,scope,setting))
def val(co,m,t,scope='all',setting='main'):return float(get(co,m,t,scope,setting)['MAPE'])
def table(co,methods):
 s='| 方法 | 推力平均相对误差 | 扭矩平均相对误差 |\n|---|---:|---:|\n'
 for m,label in methods:s+=f'| {label} | {val(co,m,"CT"):.2f}% | {val(co,m,"CQ"):.2f}% |\n'
 return s
run=json.loads((HERE/'results/RUN.json').read_text())
s='''# 24支资料后的产品线、照片与论文比较

2026-09-09。**资料已接入并完成开发分析：产品线对合并样本的扭矩有小幅帮助，照片对推力有帮助，两个效果均未形成稳定、普遍的优势。** 论文传统方法经过训练内校准后仍有竞争力，本轮不能声称全面超过前人。

## 1. 资料与分析范围

1. Claude完成24支取材、独立会话复核及导出。核查：产品线名称24项获准，照片PHOTO01有14项获准；全部600题中334项准入、31项待定、31项拒绝、204项未知。这些是资料状态，不是预测准确率或600个独立科研样本。24包内容复核为pass，但最终包状态17个pending、7个partial，不等于全题通过；复核没有操作系统级断网，不升级其验收结论。
2. 沿原名单保留20个开发型号，组成Thin Electric 6、Sport 4、GF Series 4、Scimitar 6。APC Sport 8×4、14×13，GF 9×4、11×5四项继续保留待查，本轮不读其性能、不计算成绩。已取材不代表这些型号成为全新验证样本。
3. Scimitar9×5的叶数原导出待定，是量测字段格式造成；用精确厂商型号和系列全部两叶的原文补充确认。原包不改，另报告排除此支的敏感性。GF10×6、Scimitar11×6的UIUC索引没有静态链接，但官网精确文件可取得，与本地字节完全一致，两项来源已核实。
4. 20型号共318条静态记录，所有转速一起按型号留出。每次训练完全排除测试型号；每型号训练和评分权重相同。厂商产品线来自本轮准入记录，没有用数据库分组替代。方案和成员在本轮根任务读取性能、计算成绩前固定；这些仍是已被研究使用的开发型号。
5. 14项照片全部来自UIUC试件照片。7包版本对应仍记unknown，其余yes也不能独立证明现售目录与历史风洞试件版本完全相同。照片来源与性能同属UIUC本身不构成目标泄露，但不能代表任意购物网站照片的有效性，也不是完整三维或实物计量精度证明。

## 2. 产品线的额外帮助

合并20型号训练，所有方法使用相同留出身份和测点；仅按既定顺序增加信息。主岭参数固定0.0125。

'''
s+=table('ALL20',[('B0','基本参数与二次项'),('B1','再加品牌'),('B2','再加厂商产品线')])
s+='''
主要比较是最后两行：推力变化+0.12个百分点，扭矩变化−0.74个百分点。两个目标都是11支改善、9支变差。按型号配对重抽样的开发性区间分别为−1.98至+2.24、−2.81至+1.54个百分点，均跨零，不能称稳定总体收益。

合并训练后，分别看两个品牌，推力均略变差；扭矩APC降低1.03个百分点，Master Airscrew降低0.46个百分点。详细逐线结果见SUMMARY.csv，不能仅以总体平均代替各组表现。

为检验是否依赖跨品牌训练，还各自只用本品牌10支重训：

| 训练范围 | 基础模型推力 → 加产品线 | 基础模型扭矩 → 加产品线 |
|---|---:|---:|
'''
for c,label in [('APC10','仅APC'),('MA10','仅Master Airscrew')]:
 s+=f'| {label} | {val(c,"B1","CT"):.2f}% → {val(c,"B2","CT"):.2f}% | {val(c,"B1","CQ"):.2f}% → {val(c,"B2","CQ"):.2f}% |\n'
s+='''
品牌内结果方向不一致：APC推力变差，Master Airscrew推力改善；两品牌扭矩都略变差。这是另一种训练范围的结果，不能与合并训练混为一次产品线增量。它表明目前的产品线帮助依赖数据和模型设置。

## 3. 照片的额外帮助

14个合格照片型号单独比较，两种方法都只用这14支训练与评分，不用20支的基准与14支结果相减。

'''
s+=table('PHOTO14',[('B2','基本参数、品牌、产品线'),('B3','再加PHOTO01局部宽度')])
s+='''
推力降低3.01个百分点，8支改善、6支变差；扭矩增加0.65个百分点，9支改善、5支变差，少数较大恶化使平均反向。开发性区间都跨零。照片子集中Sport与GF各只有2个型号，留出一个后该线仅余一个，结果只作探索。

推力改善明显受APC Thin Electric14×12影响：该型号的误差从63.41%降至35.33%，仍然很大；其尺寸/螺距比处于本折训练矩形范围之外。不能删除它后只报更漂亮的总体结果。对这支桨，照片改善推力的同时，扭矩误差变差10.58个百分点。

预先安排的补充叶数敏感性中，排除Scimitar9×5再训练，其余13支照片的推力改善仅0.69个百分点，扭矩仍变差0.41个百分点。成员变化后改善幅度变化较大，也提示小批结果的不确定性。

## 4. 与论文方法在同一数据上比较

下表全部用20个开发型号、相同静态测点、相同型号等权平均相对误差。发表公式直接应用；可训练的方法每次只用外折训练集。

'''
s+=table('ALL20',[('L225','L225：发表螺距比经验公式'),('P181_nominal','P181：发表默认常数'),('P181_train_calibrated','P181：本项目训练内校准变体'),('B0','本项目基本参数回归'),('B2','本项目加入品牌与产品线')])
s+='''
1. （L225）Kedarisetty与Manathara2023用螺距比估计系数，引它比较仅尺寸比例的经验方法。本轮当前模型两项平均误差低于发表公式；但该式原目标是曲线拟合静态截距，本轮用直接静态值，而且论文训练型号与UIUC可能重叠。这是发表模型的应用检验，不是重做作者原实验或证明外部独立胜出。
2. （P181）Shi等2017以目录参数和经验常数计算静态系数，引它作为传统选型方法。默认公式在当前数据上误差大；每次仅用训练型号，在旧G21的1296组常数加nominal中选一组后，推力优于我们的产品线模型，扭矩略差。校准变体由本项目实现，数字不属于作者原报成绩。没有在测试误差上逐桨调参。
3. （P001）Claro等2026用仿真和实测训练神经网络，引它作为机器学习方法参考。尚缺作者完整训练数据、数据生成与实现配置的完整复现，表9静态案例还存在型号名歧义。本轮无法给出其同条件成绩，未将自己训练的普通神经网络冒充论文复现。下一步若需要严格对照，应先澄清型号并取得训练资料；没有对外发送邮件。
4. （L226）Santos与Gamboa2020的单系列四次模型保留前轮受限结构比较。小批每线仅4至6支，不足以支撑15参数高阶重拟；本轮没有再次制造该比较的高误差。原文7.96%不是本轮静态留出成绩。

## 5. 参数敏感性

以下都是误差的百分点变化，负数表示增加信息后改善；主结果不被其中更好的一列替换。训练内选择是每个目标各自用B1做内部整型号留出选惩罚，再把同一惩罚用于本外折各B模型。

| 设置 | 产品线：推力 | 产品线：扭矩 | 照片：推力 | 照片：扭矩 |
|---|---:|---:|---:|---:|
'''
for setting,label in [('main','主值0.0125'),('alpha_0.001','0.001'),('alpha_0.1','0.1'),('alpha_1','1'),('nested_B1','训练内选择')]:
 vals=[]
 for co,l,r in [('ALL20','B1','B2'),('PHOTO14','B2','B3')]:
  for target in ['CT','CQ']:
   q=next(x for x in P if (x['cohort'],x['setting'],x['scope'],x['target'],x['left'],x['right'])==(co,setting,'all',target,l,r))
   vals.append(f'{float(q["change_pp"]):+.2f}')
 s+='| '+label+' | '+' | '.join(vals)+' |\n'
s+='''
合并样本扭矩的产品线变化在这些设置下均为改善，但品牌内单独训练并未重现这一方向；照片推力方向一致、幅度变化较大。所有这些是同一旧开发数据的敏感性，不能当成多次独立验证。样本只有20或14个型号，不能把转速条数、拟合次数或bootstrap次数当样本量。

## 6. 可以汇报的成果与下一步

1. **已经完成的工作**：真实厂商产品线资料进入统计模型；公开照片的局部宽度进入同子集模型；两篇发表公式与当前模型已在同一数据、同一误差定义下计算。流程完成不等于新颖性、实物精度或稳定预测收益已证明。
2. **目前最值得保留的方向**：在已有品牌和产品线范围内，继续验证扭矩预测是否受益。现有收益小、区间宽，需与Zi讨论什么改进幅度有工程意义。推力的产品线标签收益没有稳定支持；照片与推力关系可保留为条件较好的图像子研究。
3. **补取应针对缺项**：开发20支中缺PHOTO01的是Thin Electric8×4、13×8，Sport8×5、9×8，GF9×5、11×8。若以后扩大照片验证，优先这些已定名单的缺项；不因预测成绩挑选容易改善的型号，本轮未启动补取。还应优先弄清历史样件与厂商当前型号版本能否对应。
4. **向Zi提出三个具体问题**：是否接受当前已知产品线内的扭矩预测范围；是否认可UIUC试件照片作为受控资料来源，同时另设普通商品图验证；最终独立确认应如何处理已反复使用的性能数据，以及四个仍保留待查的候选。问题已整理，尚未发送。
5. **不能说的话**：不能说24支均为新验证数据；不能说产品线普遍提高推力与扭矩；不能说照片重建了完整三维；不能说已全面超过论文；不能用新一轮开发评分证明LLM本身创造了这些气动信息。

## 7. 复核与文件

'''
s+=f'本次计算包含{run["fits_including_inner"]}次岭拟合（含内部选择），产生{run["predictions"]}条带目标名称的预测记录。独立复算已通过：全部26,388条预测、68次内部选参、54次论文参数网格选择和全部指标一致。最大预测相对差3.16×10⁻¹³。根任务另从原静态文件独立读取318行核对一致。见`root_review/REVIEW.json`、`root_review/REVIEW.md`和`ROOT_DATA_CHECK.json`。\n\n'
s+='''1. `PROTOCOL.md`、`FREEZE.json`、`COHORT.json`：评分前规则、文件指纹和成员。四个保留目标未被根计算读取。
2. `COVERAGE.csv`、`input_review/`：24支资料覆盖、逐包指纹、两项官方静态来源和补充叶数依据。
3. `results/DATA.csv`：仅20开发型号实测行；`PREDICTIONS.csv`、`MODEL_METRICS.csv`、`SUMMARY.csv`、`PAIRED.csv`：全量结果，不只保存有利方法。
4. `results/FOLDS.csv`：每折训练身份、惩罚、内部选择损失和P181常数；`RUN.json`：目标文件指纹和实际运行范围。
5. `run_analysis.py`：主程序；`formula_review/`：论文公式独立推导与虚拟输入核对；`root_review/`：独立数值复算。
6. 旧结果与当前结果样本、输入及算法不同，不能把旧94型号的7.14%/8.08%与本轮20型号相减解释为新资料让模型退步。

![主要比较](comparison.png)

图中每组使用相同成员；两幅图的样本数不同，不能跨图比较改善幅度。纵轴为型号等权平均相对误差。
'''
(HERE/'REPORT.md').write_text(s)
# Standalone figure; English labels avoid dependence on a CJK font installation.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
for ax,(co,a,b,title,names) in zip(axes,[('ALL20','B1','B2','Manufacturer line: 20 models',['Basic + brand','+ product line']),('PHOTO14','B2','B3','Local photo width: 14 models',['Basic + brand + line','+ photo width'])]):
 x=np.arange(2)
 for offset,m,label,color in [(-.18,a,names[0],'#8596a7'),(.18,b,names[1],'#177e89')]:
  vs=[val(co,m,t) for t in ['CT','CQ']]; bars=ax.bar(x+offset,vs,width=.34,label=label,color=color)
  ax.bar_label(bars,labels=[f'{v:.2f}%' for v in vs],padding=3,fontsize=10)
 ax.set_xticks(x,['Thrust CT','Torque CQ']);ax.set_ylabel('Mean model error (%)');ax.set_ylim(0,17);ax.set_title(title);ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.savefig(HERE/'comparison.png',dpi=180)
fig.savefig(HERE/'comparison.pdf')
print('REPORT.md and standalone figures generated.')

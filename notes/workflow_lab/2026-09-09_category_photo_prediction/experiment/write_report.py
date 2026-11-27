from pathlib import Path
import csv,json
P=Path(__file__).resolve().parent
def read(n):
 with (P/n).open() as f:return list(csv.DictReader(f))
s=read('SUMMARY.csv');pairs=read('PAIRED.csv');run=json.loads((P/'RUN.json').read_text());refit=read('DELETE_REFIT_SUMMARY.csv') if (P/'DELETE_REFIT_SUMMARY.csv').exists() else []
lines=['# 同样本预测比较结果','', '本轮结果属于重复使用开发资料的比较。分类来源分别保存；厂商设计线、经销商设计线和厂商用途没有合并为一项。','', '## 固定参数结果','', '|队列|方法|型号数|CT MAPE %|CQ MAPE %|','|---|---|---:|---:|---:|']
for c in ['EXTENDED','PHOTO']:
 methods=['B0','B1','B2M','B2D','B2A','B2ALL','INT'] if c=='EXTENDED' else ['B1','P','B2ALL','ALLP']
 for m in methods:
  rows={r['target']:r for r in s if r['cohort']==c and r['setting']=='fixed' and r['method']==m and r['scope']=='all'}
  lines.append(f"|{c}|{m}|{rows['CT']['n_models']}|{float(rows['CT']['MAPE']):.3f}|{float(rows['CQ']['MAPE']):.3f}|")
lines += ['', 'B0为基本参数，B1增加品牌，B2M增加厂商设计线，B2D增加经销商设计线，B2A增加厂商用途，B2ALL同时加入三个独立来源变量。P为B1加PHOTO01，ALLP为B2ALL加PHOTO01。INT只增加预定分类与尺寸交互，属于次要比较。','', '## 配对变化','', '负数表示右侧方法误差较低。区间是型号配对重采样的开发性描述，不能作为总体显著性结论。','', '|队列|比较|目标|变化百分点|95%描述区间|改善/恶化|','|---|---|---|---:|---|---|']
for r in pairs:
 if r['setting']=='fixed' and r['scope']=='all':lines.append(f"|{r['cohort']}|{r['left']}→{r['right']}|{r['target']}|{float(r['change_pp']):.3f}|[{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]|{r['improved']}/{r['worse']}|")
lines += ['', '## 调参比较','', '每方法每目标在训练内整型号留一选择alpha，属于预声明次要结果，不替换固定参数主结果。','', '|队列|方法|CT MAPE %|CQ MAPE %|','|---|---|---:|---:|']
for c in ['EXTENDED','PHOTO']:
 for m in (['B0','B1','B2M','B2D','B2A','B2ALL','INT'] if c=='EXTENDED' else ['B1','P','B2ALL','ALLP']):
  r={r['target']:r for r in s if r['cohort']==c and r['setting']=='nested' and r['method']==m and r['scope']=='all'};lines.append(f"|{c}|{m}|{float(r['CT']['MAPE']):.3f}|{float(r['CQ']['MAPE']):.3f}|")
lines += ['', '## 限制与检查','', '- 原20复验沿用旧编码，逐点最大绝对差为 '+str(run['old20_max_absolute'])+'；新对称类别编码的惩罚尺度不同，不把旧20与扩展绝对分数差异归因为新增资料。','- 全队列和照片子集分别固定共同训练、留出与评分；RPM行数不作为型号数。APC Slow Flyer仅两型号，外折只余一支同类、部分内折无同类。','- 经销商线只对应Graupner，厂商用途只对应GWS；共享系数变化可能使没有相应分类资料的品牌预测也改变，不能说这些品牌因此获得厂商设计线资料。逐品牌及逐来源类结果见SUMMARY.csv。','- PHOTO01仅为已有照片局部宽度，质量层级和原件指纹随COHORT保存，无实物标定、完整三维或新型号独立精度保证。','- 初次冻结后已读开发性能才收到用途双语核查通知；停止拟合时无结果表、未查看成绩。只根据原厂商产品代码对应修正别名后重新冻结，原文保留。不称完全读取性能前冻结。','- 每次外层最终拟合用增广最小二乘复算，最大预测相对差为 '+str(run['max_svd_relative'])+'；独立复核另见../review。','- DELETE_SCORE_SENSITIVITY.csv仅删除评分构成；DELETE_REFIT_SUMMARY.csv删除该型号后重新拟合，均不用于更换主方案。','', '## 文件','', 'PROTOCOL.md为方案；COHORT.json/FOLDS.json/FREEZE.json为输入与折分；DATA.csv为开发测点；PREDICTIONS.csv为逐点预测；FIT_LOG.csv为alpha、训练名单、支持数与范围；MODEL_METRICS.csv为逐型号误差；SUMMARY.csv和PAIRED.csv为汇总与配对。']
if refit:
 lines += ['', '## 删除型号后重训','', '|队列|比较|目标|变化百分点范围|方向翻转次数|','|---|---|---|---|---:|']
 keys=sorted({(r['cohort'],r['left'],r['right'],r['target']) for r in refit})
 for c,a,b,t in keys:
  v=[float(r['change_pp']) for r in refit if (r['cohort'],r['left'],r['right'],r['target'])==(c,a,b,t)];main=next(float(r['change_pp']) for r in pairs if r['cohort']==c and r['left']==a and r['right']==b and r['target']==t and r['setting']=='fixed' and r['scope']=='all');lines.append(f'|{c}|{a}→{b}|{t}|[{min(v):.3f}, {max(v):.3f}]|{sum(x*main<0 for x in v)}|')
lines += ['', '## 品牌内对应来源比较', '', '下表所有模型都用完整37开发型号训练并整型号留出，只按品牌汇总留出误差；不是各品牌分别训练。品牌方向不同，不把整体结果说成厂商产品线普遍改善。', '', '|品牌|对应来源|CT B1→分类 MAPE %|CQ B1→分类 MAPE %|', '|---|---|---:|---:|']
for brand,method in [('APC','B2M'),('Master Airscrew','B2M'),('Graupner','B2D'),('GWS','B2A')]:
 values={}
 for target in ['CT','CQ']:
  a=next(r for r in s if r['cohort']=='EXTENDED' and r['setting']=='fixed' and r['scope']=='brand:'+brand and r['method']=='B1' and r['target']==target)
  b=next(r for r in s if r['cohort']=='EXTENDED' and r['setting']=='fixed' and r['scope']=='brand:'+brand and r['method']==method and r['target']==target)
  values[target]=f"{float(a['MAPE']):.3f}→{float(b['MAPE']):.3f}"
 lines.append(f"|{brand}|{method}|{values['CT']}|{values['CQ']}|")
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')

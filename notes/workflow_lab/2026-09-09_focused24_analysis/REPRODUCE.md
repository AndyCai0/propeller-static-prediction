# 复算入口

1. 本目录根程序、成员与规则已冻结。使用Python3与numpy；图表额外需要matplotlib。原始数据与24包存于同一仓库既有路径。运行前会核输入与源代码SHA256，不会自动接收变动后的包。
2. 只验证现有预测，可运行：

```sh
/opt/miniconda3/bin/python3.13 -B notes/workflow_lab/2026-09-09_focused24_analysis/root_review/verify.py
```

3. 重新运行会覆盖本目录results。需保留当前结果时先复制整个本目录及对应原输入，再运行：

```sh
/opt/miniconda3/bin/python3.13 -B notes/workflow_lab/2026-09-09_focused24_analysis/run_analysis.py run
/opt/miniconda3/bin/python3.13 -B notes/workflow_lab/2026-09-09_focused24_analysis/root_review/verify.py
/opt/miniconda3/bin/python3.13 -B notes/workflow_lab/2026-09-09_focused24_analysis/write_report.py
```

4. 不重复运行prepare，也不删除FREEZE.json以忽略输入变化。原20开发与4保留角色继续有效。运行时间戳会变，预测数值、成员和指标才是重现核对对象。
5. input_review/audit.py是原审计脚本存档，含当次临时目录位置；SOURCE_HTTP_CHECK.json是实际请求记录，重跑建模不需要联网，也不重新调用Claude。
6. root_review/REVIEW.json是正式审查记录；verify.py重跑产物名为VERIFICATION.json。ROOT_DATA_CHECK.json是根任务以numpy.loadtxt对318原始行另行核对的记录。

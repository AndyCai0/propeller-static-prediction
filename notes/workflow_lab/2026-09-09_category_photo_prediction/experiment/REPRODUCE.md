# 复现

从项目根目录执行：

```sh
python3 notes/workflow_lab/2026-09-09_category_photo_prediction/experiment/run.py run
python3 notes/workflow_lab/2026-09-09_category_photo_prediction/experiment/run.py delete_refit
python3 notes/workflow_lab/2026-09-09_category_photo_prediction/experiment/write_report.py
```

不要对现有文件执行prepare；现有FREEZE必须保留。run.py在数值执行结束后只修正prepare的历史读取标记逻辑，实际执行版本见run_executed.py，修订记录见CODE_AMENDMENT.json。预测、折分、成员与数值函数未修改。FREEZE_EXECUTED.json保存运行时最终输入指纹；当前FREEZE另包含该数值执行代码及元数据修订后代码指纹。

运行只读取已冻结开发清单中的UIUC静态原件及旧ALL20预测表。四保留型号仅身份和路径出现在冻结清单，不读取它们性能。DELETE_REFIT使用本轮DATA.csv开发行。所有输出覆盖本experiment目录对应结果文件。

报告使用型号等权MAPE。PHOTO队列包含31型号，EXTENDED包含37型号；原20复验独立保留旧对比编码。训练内alpha选择不读取外折测试值，类别词表、中心化和标准化均从训练集建立。

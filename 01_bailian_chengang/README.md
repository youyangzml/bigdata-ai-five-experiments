# 百炼成钢（第一章）

连续工业过程双目标预测：预测下一生产批次的产出量（`pred_output`）与作业总时长（`pred_duration`），评价指标 WMAPE 与 Score。

## 代码

- `features.py`：严格时间因果的多粒度特征构建（需指定数据目录 `BAILIAN_DATA`）。
- `evaluate.py`：时间留出与滚动三折评估。
- `train_predict.py`：强正则岭回归与 LightGBM 对照，生成最终预测。
- `result_final.csv`：最终提交结果。

## 原始数据

**本目录不包含原始数据。** 课程学生包 README 明确写明「数据仅限本课程教学与作业使用，不得对外传播」，因此原始数据单独存放于私有仓库：

- 私有仓库：<https://github.com/youyangzml/bigdata-ai-bailian-student-data>（`student_package/` 下 8 个文件）
- 如需下载复现，请联系仓库所有者 GitHub [@youyangzml](https://github.com/youyangzml)（发消息或在主仓库提 Issue 留下你的 GitHub 账号），由所有者将你加为 Collaborator 开通访问权限。

拿到数据后运行：

```bash
BAILIAN_DATA=/path/to/student_package python 01_bailian_chengang/features.py
```

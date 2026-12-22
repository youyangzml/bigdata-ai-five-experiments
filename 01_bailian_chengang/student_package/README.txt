《大数据与人工智能》课程开放算法挑战——学生数据包

任务：基于预测时刻及之前的多源历史数据，预测下一生产批次的产出量和作业总时长。

文件：
1. samples_train.csv：训练样本，含 target_output 和 target_duration。
2. samples_test.csv：测试样本，不含标签。
3. process_hourly.csv：小时级过程状态。
4. event_records.csv：事件级调整记录。
5. history.csv：训练期已经完成的历史批次实绩。
6. result_template.csv：提交模板。
7. data_dictionary.xlsx：字段定义。

信息边界：对每个样本只能使用 reference_time 及之前已经产生的数据。禁止使用未来信息。
提交字段：sample_id、pred_output、pred_duration。
切分方式：按时间顺序切分；训练集截至 2024-11-01 之前，测试集为 2024-11。
注意：数据仅限本课程教学与作业使用，不得对外传播。

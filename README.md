# 大数据与人工智能 · 五次实验代码

对外经济贸易大学《大数据与人工智能》（04001012）五次课堂实验的可复现代码与提交文件。
报告正文见课程结课作业《大数据与人工智能五次实验报告》。

| 章节 | 实验 | 任务 | 评价指标 | 主要方法 | 验证结果 |
|---|---|---|---|---|---|
| 第一章 | 百炼成钢 | 连续工业过程双目标预测（产出量 / 作业时长） | WMAPE、Score | 严格时间因果的多粒度特征 + 强正则岭回归 / LightGBM 对照 | 时间留出：WMAPE 16.89% / 16.37%，Score 83.37；滚动三折均分 83.55 |
| 第二章 | 针知灼见 | 单帧图像针刺深度测量（mm） | MAE | NCC 针柄模板跟踪 → SVD 主轴 → PAVA 保序回归 → 尾部外推 → Kalman 平滑 | 训练留一 MAE 0.3128 mm；线上 MAE 0.4153 mm（目标 ≤0.45） |
| 第三章 | 股市浮沉 | 9 日 OHLC → 第 10 日最低 / 最高价 | MAE、MAPE、PICP、Width-SMAPE、Score | 鞅中心 + 分位回归宽度规则 + 覆盖率校准 + 重要性加权评估 | 线上实测 Score 93.08（第 2 名）；测试域加权 OOF：Score 94.36，PICP 94.49%，MAE 0.8863 |
| 第四章 | 长尾疑云 | 32×32 长尾图像 10 分类 | Macro-F1 | ImageNet 预训练 ResNet-50/18 冻结特征 + 翻转 TTA + Logistic 集成 + 先验校正 | 5 折 OOF：Macro-F1 0.5556，Accuracy 0.6931；线上 49.63%（第 3 名） |
| 第五章 | 油温时序 | 168×6 调度计划 → 未来 96 小时油温 | MAE | 逐时间步预测头 BiGRU（2 种子集成）+ 岭回归基线对照 | 留出验证 0.6492；线上 MAE 0.6312（第 1 名，第 1 次提交 0.9860）；EWMA+岭回归 1.19、线性 2.93、均值 6.09 |

## 目录结构

```
bigdata-ai-five-experiments/
├── README.md
├── requirements.txt
├── 01_bailian_chengang/     # 百炼成钢：特征构建、模型对照、最终预测（仅代码，原始数据为私有数据，见下）
├── 02_zhenzhi_zhuojian/     # 针知灼见：模板跟踪 + 保序映射 + Kalman 平滑、消融
│   └── student_package/     # 课程发布的原始数据（257 张针部照片 + 训练标签等，约 74MB）
├── 03_gushi_fuchen/         # 股市浮沉：区间预测规则与评估说明
│   └── student_package/     # 课程发布的原始数据（train.csv / test.csv / metadata.json，约 333KB）
├── 04_changwei_yiyun/       # 长尾疑云：冻结特征提取、交叉验证、集成
│   └── student_package/     # 课程发布的原始数据（756 张 32×32 图像 + 标签，约 3.2MB）
└── 05_youwen_shixu/         # 油温时序：BiGRU 训练与岭回归基线
    └── student_package/     # 课程发布的原始数据（train_x/train_y/test_x.npy，约 71MB）
```

## 原始数据说明

- **第二～五章的课程学生包原始数据已随本仓库提供**，位于对应实验目录下的 `student_package/`（针知灼见约 74MB、长尾疑云约 3.2MB、油温时序约 71MB、股市浮沉约 333KB），拿到仓库即可复现。
- **第一章「百炼成钢」的原始数据属于私有数据，不在本公开仓库中。** 课程学生包 README 明确写明「数据仅限本课程教学与作业使用，不得对外传播」，因此该数据单独存放于私有仓库：**[youyangzml/bigdata-ai-bailian-student-data](https://github.com/youyangzml/bigdata-ai-bailian-student-data)**。
  - **如何获取下载权限**：如果你需要复现第一章实验、想下载这份原始数据，请联系仓库所有者 **GitHub [@youyangzml](https://github.com/youyangzml)**（发 GitHub 消息，或在主仓库提 Issue 留下你的 GitHub 账号），由所有者将你的账号加为私有仓库的 Collaborator，之后即可查看并 `git clone`。
  - 该私有仓库内包含 `student_package/` 全部 8 个文件（`samples_train.csv`、`samples_test.csv`、`process_hourly.csv`、`event_records.csv`、`history.csv`、`result_template_提交模板.csv`、`data_dictionary.xlsx`、`README.txt`），内容与课程原始学生包一致。
- 各包的字段定义、格式与使用边界见包内 `README.txt` / `README.md` 以及 `data_dictionary.xlsx`。
- 数据由课程组提供，**版权归课程组所有，仅限本课程学习与作业使用，请勿用于其他用途或对外二次传播**。
- 为控制仓库体积，未入库的内容：中间缓存与特征文件（`*.npz`、`*.pt`、`*.pkl`、`*.log`）、重复的压缩包与课件、以及课程未提供的测试集真值。油温实验原始 `sample_submission.csv` 模板在提交过程中已被最终预测覆盖，提交结果见 `05_youwen_shixu/submission.csv`，模板格式（97 列、编号 0～3388）见 `05_youwen_shixu/student_package/README.txt`。

## 复现提示

- 运行环境：macOS（Apple Silicon），Python 3.13，numpy 2.5 / pandas 2.3 / scikit-learn 1.9 / lightgbm 4.7 / xgboost 3.4 / PyTorch 2.11（MPS）。
- 第一章：原始数据需从私有仓库 `youyangzml/bigdata-ai-bailian-student-data` 获取（无权限请按上文联系 @youyangzml 开通），拿到 `student_package` 后运行 `BAILIAN_DATA=/path/to/student_package python 01_bailian_chengang/features.py` 生成特征缓存，再运行 `evaluate.py` 与 `train_predict.py`。
- 第二章：`python 02_zhenzhi_zhuojian/predict_final.py 02_zhenzhi_zhuojian/student_package --output submission.txt --loo`。
- 第三章：`python 03_gushi_fuchen/solution.py`（脚本默认读取同目录的 `train.csv` / `test.csv`，数据在 `03_gushi_fuchen/student_package/`，可复制到脚本同目录或按脚本内路径调整）。
- 第四章：按 `04_changwei_yiyun/作业说明.md` 中的三步依次运行 `extract.py`、`frozen_final.py`、`ensemble.py submit`，数据目录为 `04_changwei_yiyun/student_package/`。
- 第五章：数据在 `05_youwen_shixu/student_package/`（`train_x.npy`、`train_y.npy`、`test_x.npy`），复制到脚本同目录后运行 `python 05_youwen_shixu/train_submit_final.py step 24 0,1`（逐时间步 BiGRU，2 种子集成），输出 `pred_sub_step_ens.npy` 后按 `作业说明.md` 写成提交 CSV；`train_final.py` 为早期池化 BiGRU（第 1 次提交），`exp_seq.py` 为 NetStep/NetCat/NetDec 结构对照。

各实验的详细指标、版本迭代与被否决的尝试见对应子目录内的说明文档与结课报告。

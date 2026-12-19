# 复现材料｜基于 CLIP 的菜品图像识别

本实验以 Food-101 官方划分为数据依据，使用 OpenAI CLIP ViT-B/32 的冻结权重。结果目录内含全部逐张预测、训练记录、置信区间、成员清单和不含原始菜品照片的实验图表。

## Windows 复现

本机项目环境使用 Python 3.10.6，PyTorch 2.14.0+cpu、Torchvision 0.29.1+cpu，按 requirements-formal.txt 安装其余依赖。先安装配套的 CPU 版 PyTorch 与 Torchvision，再执行其余命令。

    python -m venv --system-site-packages .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-formal.txt

将 Food-101 官方压缩包下载到 data/formal/food-101.tar.gz。可使用下方官方链接，或运行 work/download_dataset.py。准备脚本核对 Torchvision 登记的 MD5，完成解压和清单导出，系统需要 tar 命令。模型首次使用时由 OpenAI CLIP 下载，后续读取本地权重并核对 SHA-256。

    .\.venv\Scripts\python.exe prepare_formal.py --extract
    .\.venv\Scripts\python.exe encode_features.py test
    .\.venv\Scripts\python.exe evaluate_formal.py zero
    .\.venv\Scripts\python.exe evaluate_formal.py prompt-ablation
    .\.venv\Scripts\python.exe encode_features.py train
    .\.venv\Scripts\python.exe evaluate_formal.py few
    .\.venv\Scripts\python.exe verify_experiment.py
    .\.venv\Scripts\python.exe make_figures.py
    .\.venv\Scripts\python.exe check_prompt_contrasts.py

同一缓存中的配置、样本清单会被校验。计算中断时重复相应的 encode_features.py 命令即可。准备脚本仅在首次提取官方压缩包时使用 --extract。

## 产物

- protocol.json 固定提示词、采样、训练和区间估计规则。
- data_summary.json、features_*_manifest.csv、split_manifest.csv 可查样本范围和随机种子。样本标识对应官方压缩包内的类别和文件名。
- zero_results.json、few_results.json 和 few_runs.csv 支撑正文表 5-1、5-2 和 5-4。
- predictions_zero.csv 和 predictions_few.csv 包含真实类别、前五位、首位分数、真实类分数和命中标记。零样本使用余弦相似度，少样本使用线性层 logits，分值不可直接跨分支比较。
- prompt_ablation.json 与 predictions_ablation.csv 含全部 25250 张测试图的四条单模板及四种逐条移除模板的汇总、逐图预测和相对 D 组的预测转换计数。
- training_history.csv 保存 60 轮训练目标、验证损失和验证准确率。
- confusion_*.csv 为完整混淆矩阵，confusion_pairs.csv 与 error_cases.csv 追溯论文失败案例。
- figures 目录提供可公开的实验图表。make_figures.py 生成六幅主实验图。包含原始照片的失败案例图和样例图可依据 error_cases.csv、figure_sample_manifest.csv 从 Food-101 官方数据集核对，08 按类散点的数据见 class_coverage.csv，09 为论文提出的人工复核流程示意图。
- check_prompt_contrasts.py 与 prompt_contrast_check.csv 记录 McNemar 精确检验和 Holm 校正结果。outputs/pilot_predictions.csv 保存先导试验预测。
- validation_complete.json 记录独立核对的范围和配置文件哈希。

[Food-101 官方出处](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)  [CLIP 官方代码](https://github.com/openai/CLIP)

## 数据来源与使用

Food-101 图片来自 ETH Zurich 提供的菜品识别数据集。请从官方入口下载约 4.65 GiB 的原始数据归档，遵循随数据附带的许可协议。本仓库提供实验脚本、独立产生的实验结果和可追溯的样本清单。

- [Food-101 原始下载地址](https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz)
- [Food-101 数据集原论文](https://doi.org/10.1007/978-3-319-10599-4_29)
- [CLIP 原论文](https://proceedings.mlr.press/v139/radford21a.html)

只需 NumPy 即可对已归档的逐图预测及指标执行独立核验，在仓库根目录运行 `python verify_experiment.py` 和 `python check_prompt_contrasts.py`。

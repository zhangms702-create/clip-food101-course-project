# 基于 CLIP 的菜品图像识别研究

深度学习课程实验复现仓库。实验采用冻结的 CLIP ViT-B/32，在 Food-101 的全部 25,250 张官方测试图上比较零样本提示词和少样本线性探测。

## 实验结果及复现材料

[下载完整实验材料](experiment-materials.zip)

压缩包包含完整逐图预测、样本划分、提示词消融、训练日志、统计检验、实验图表、协议及数据校验清单。仓库根目录提供主要 Python 实验代码、固定实验配置和复现说明。

| 实验设置 | Top-1 准确率 |
| --- | ---: |
| 食物语境提示词（单模板） | 84.01% |
| 四模板集成 | 84.28% |
| 每类 64 张训练图的线性探测（三次均值） | 83.23% |

## 核验与复现

1. 下载并解压 `experiment-materials.zip`。
2. 按压缩包中的 [README-formal.md](README-formal.md) 配置依赖。
3. 在解压后的目录运行 `python verify_experiment.py`，核对逐图预测、样本划分、汇总指标及最佳训练轮次。
4. 运行 `python check_prompt_contrasts.py`，核对配对统计检验结果。
5. 如需重新运行全部实验，下载 Food-101 原始数据集并依照复现说明操作。

## 公开数据及模型来源

- [Food-101 官方数据集](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
- [Food-101 官方压缩包（约 4.65 GiB）](https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz)
- [Food-101 原始论文](https://doi.org/10.1007/978-3-319-10599-4_29)
- [OpenAI CLIP 原始代码](https://github.com/openai/CLIP)
- [CLIP 原始论文](https://proceedings.mlr.press/v139/radford21a.html)

原始菜品照片由数据集官方渠道提供。使用图片时请遵循原数据集许可协议。本仓库保存独立完成的实验材料及可追溯的样本编号。

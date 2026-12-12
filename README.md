# 机器学习与神经网络导论：第 4、5 题

运行环境：Python 3.10+，依赖见 `requirements.txt`。

```powershell
python run_experiments.py --q4-xlsx <回归预测.xlsx> --q5-archive <enron1.tar.gz> --work-dir work --output results.json
```

第 4 题使用随机森林、手写一隐层 ReLU MLP、RBF 核岭回归；前 30 个连续变量按训练集标准化，药物类别按训练集 one-hot 编码。测试集仅用于最终评估。

第 5 题使用监督式 mean-field 变分贝叶斯多项式朴素贝叶斯。文本采用词频特征；Dirichlet 变分参数有闭式坐标更新。由于训练标签可见，变分后验在该族中与共轭后验一致，坐标更新单步收敛。

# SidelightRec

**假如用户只看到第 3 条，长尾电影还有机会出现吗？**

SidelightRec interleaves two score-sorted groups. It finds the largest feasible personalized long-tail quota, enforces a discounted score budget at every prefix and returns a checkable trace. The core uses only the Python standard library.

![MovieLens 1M sensitivity curve for long-tail share and nDCG at five score budgets](frontier.svg)

## 不下载数据也能试

```bash
git clone https://github.com/Lihuad421/SidelightRec.git
cd SidelightRec
python sidelight.py --share 0.5 --budget 0.04 --k 6
```

示例里原始前六名都是热门项。重排后返回零基下标 `[0, 6, 1, 7, 2, 8]`，第 2、4、6 位各出现一部冷门电影。六个前缀的模型分数损失中，最大值约为 3.21%。把预算改为 0 后，观察能兑现的名额如何变化。

```python
from sidelight import preference, rerank

scores = [1.00, 0.99, 0.98, 0.97, 0.96, 0.95]
tail = [False, False, False, False, True, True]
share = preference(liked_tail=7, likes=10, prior=0.30)
plan = rerank(scores, tail, share, k=4, budget=0.05)
print(plan.indices, plan.tail_counts, plan.losses)
assert max(plan.losses) <= 0.05 + 1e-12
```

输入应为已经过滤过的候选，分数有限且非负。原下标负责打破并列。`requested` 是四舍五入后的目标，`feasible` 是能兑现的最大下限，实际出现的尾部数量还可能更多。也可用 `--input list.json` 传入包含 `scores` 和 `tail` 两个数组的对象。

## 为什么要同时约束每个前缀

只要求前 10 条有 3 部长尾电影，最容易把它们全放在末尾。这里给出两个可检查的约束。设列表长度为 K，当前考虑的尾部名额为 q。对每一个位置 r，

- 前 r 条至少出现 `floor(q × r / K)` 个长尾项。
- 前 r 条的累计折扣分数至少达到原排序在相同长度时的 `1 − budget` 倍。第 j 位的权重是 `1 / log2(j+1)`。

**这个预算控制的是打分模型给出的值。** 真实用户的喜好仍需用未来互动单独评估。

### 求解过程

同组内把高分项提前不会改变组别，也不会降低任何前缀的分数。因此只需归并两条降序队列。走到 `(r,t)` 时已用 t 个长尾项和 r−t 个热门项，所有可行路径剩下的选择完全相同。保留累计分数最高的路径就足够了。一个较优前缀接上同样的后缀后仍然可行。

每次尝试接入下一条热门项或长尾项，立刻淘汰违反任一约束的状态。名额可行性对 q 单调，因此可以二分搜索。排序需 O(N log N)，每次求解有 O(K²) 个状态转移。当前 Python 参考实现保存完整路径元组，复制路径的最坏时间为 O(K³) 每次求解。K 很大时可改用回溯指针。

[优化器](sidelight.py) · [不限制组内顺序的穷举对照](test_sidelight.py) · [时间回放](replay.py)

## 在真实评分上回放

使用 Python 3.11+。下面的命令安装 NumPy、运行离线测试，再从 GroupLens 获取两份压缩包并验证 SHA-256。

```bash
python -m pip install ".[benchmark]"
python -m unittest -v
python replay.py --output rerun.json
```

想先跑小数据，可加 `--only ml-100k`。下载缓存默认位于 `.data/`，也可用 `--cache PATH` 指定。参考环境为 Python 3.12 和 NumPy 2.5.5。完整指标见 [results.json](results.json)。

- 每套数据在全局时间戳的第 60、80 百分位（向下取次序统计量）切分，同一时间戳始终归后一个窗口。先用最早一段预测中间段，再扩充历史预测最后一段。
- 仅把 4 星及以上当正反馈。EASE 在历史二值矩阵上训练，正则为 100，预测负值截到 0。按历史正反馈频次划分前 20% 热门物品（数量向上取整），其余为长尾。历史零正反馈的物品排除在外。
- 至少有 5 个历史正反馈和 1 个可推荐的未来正反馈才纳入。候选为全部已知、从未评分的电影，含低分的已看项也排除，不随机采负样本。
- 个体目标为 `(历史尾部喜欢数 + 10 × 全局尾部喜欢占比) / (历史喜欢数 + 10)`。用户历史短时更多依赖全局先验。
- 评分按用户和窗口的组合平均。长尾召回只在有长尾正样本的组合上平均。配对区间按用户整体重采样 2,000 次，让重复出现的用户始终在一起。

### MovieLens 1M · 1,144 位用户 · 1,310 个用户窗口

| 方法 | nDCG@10 | 长尾召回@10 | 长尾占位 | 所有前缀满足原始名额 |
| --- | ---: | ---: | ---: | ---: |
| 热度排序 | 0.2099 | 0.00% | 0.00% | 0.00% |
| EASE | **0.2241** | 0.14% | 1.81% | 0.38% |
| 长尾加分（最高分的 10%） | 0.2225 | 0.46% | 5.54% | 3.66% |
| 只约束末位 | 0.2159 | **1.67%** | **19.19%** | 16.34% |
| SidelightRec · 4% | 0.2164 | 1.35% | 15.93% | **35.88%** |

与只约束末位相比，满足所有前缀原始名额的比例上升 **19.54 个百分点**，95% 配对区间约为 +17.33 到 +21.73 个百分点。两者 nDCG 差值的区间跨过零。若追求列表整体的长尾召回，只约束末位在这组数据上更高。

与 EASE 相比，4% 档的 nDCG 下降 0.00762，95% 配对区间约为 −0.00950 到 −0.00573。收紧到 1% 时，nDCG 为 0.2228，长尾占位为 4.81%。图中五档共享相同候选与底层模型，未根据测试结果自动挑选预算。

### MovieLens 100K · 151 位用户 · 203 个用户窗口

同样在 4% 档，长尾占位从 3.30% 到 19.95%，长尾召回从 0.55% 到 2.16%，nDCG 从 0.1656 到 0.1577。两套数据的所有重排前缀均未突破模型分数预算。

## 使用边界与来源

这是历史显式评分回放，未评分的内容不能直接当作用户不喜欢。曝光、点击和留存的因果效果需要在线实验。当前实现假设物品只属于两个互斥组，且每组内部排序固定。稠密 EASE 逆矩阵存储随物品数平方增长。

项目把个性化长尾偏好、每个截断位置的分数保护和名额搜索放入同一个优化器。相关工作包括 [EASE](https://arxiv.org/abs/1905.03375)、[FA*IR](https://arxiv.org/abs/1706.06368) 与 [个性化流行度校准](https://arxiv.org/abs/2007.12230)。

研究数据由明尼苏达大学 GroupLens 提供。参见 Harper 与 Konstan 的 [The MovieLens Datasets](https://doi.org/10.1145/2827872) 以及 [100K](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) 和 [1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) 使用条款。仓库只发布汇总统计，原始评分需从提供方获取。

代码采用 [MIT](LICENSE) 许可。开发过程中使用了 AI 辅助编程。

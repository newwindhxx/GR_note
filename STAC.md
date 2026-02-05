# STCA
## 主要贡献
1. **序列高效架构**：堆叠 目标-历史 交叉注意力（STCA）机制：优先关注目标物品与历史序列间的交叉注意力，舍弃历史自注意力，将序列长度L相关的复杂度从\(O(L^2)\)降至\(O(L)\)。通过多层堆叠，借助目标条件融合捕捉高阶依赖关系。
2. **用户中心批处理的可扩展训练**：请求级批处理RLB）方案：通过聚合同一用户的样本，使多个目标共享一份用户侧编码。RLB 可自然扩展至同一用户/会话的多请求间共享，降低内存、通信和计算开销
3. **稀疏训练，稠密推理**：长度外推训练策略，2k 的序列上进行训练， 10k序列推理，无需额外训练计算开销即可获得长序列建模带来的性能提升。
## 符号说明
用户交互历史序列 $H={(v_{i}, a_{i})}_{i=1}^{L}$，其中 $v_{j}$ 表示第 $j$ 个历史视频的特征向量，$a_{j}$ 表示其交互类型；$t$ 代表待排序的候选（目标）视频。

嵌入向量定义：$(v_{j}, a_{j})$ 对应的嵌入为 $x_{j}$，$t$ 对应的嵌入为 $x_{t}$。

$d$ 为嵌入维度，$r$ 为 SwiGLUFFN 宽度的扩展系数，$h$ 为注意力头数，$M$ 为堆叠交叉注意力层的数量。

模型输出 $\hat{y} \in[0,1]$，即视频 $t$ 的预测完成概率；$y \in\{0,1\}$ 为完成行为的真实标签。
## 总览
![Alt text](image-1.png)
## 堆叠目标交叉注意力机制（STCA）
### 3.1.1 输入编码
---
每个历史交互单元$(v_{j}, a_{j})$经嵌入得到$x_{j} \in \mathbb{R}^{d}$（融合视频特征、交互类型特征与位置特征），并构造历史序列嵌入矩阵$X=[x_{1}, \dots, x_{L}] \in \mathbb{R}^{L \times d}$；目标视频经嵌入后得到$x_{t} \in \mathbb{R}^{d}$。首先对嵌入特征施加保维的SwiGLUFFN模块（融合SwiGLU激活与线性投影），再进行层归一化操作，相关计算如下：
$$SwiGLUFFN(x) = \left( (xW_{u}) \odot \left( xW_{v}\odot \text{sigmoid}\left( xW_{v}\right) \right) \right) W_{o} \tag{1}$$
其中$W_{u},W_{v} \in \mathbb{R}^{d \times rd}$，$W_{o} \in \mathbb{R}^{rd \times d}$，$r \geq1$，$\odot$表示按元素乘积（偏置项已省略）。对矩阵按行施加该模块后进行归一化，得到历史序列与目标视频的编码特征：
$$\tilde{X}^{(i)}=\text{LN}\left(\text{SwiGLUFFN}^{(i)}(X)\right) \in \mathbb{R}^{L \times d} \tag{2}$$
$$q^{(1)}=\text{LN}\left(\text{SwiGLUFFN}^{(1)}\left(x_{t}\right)\right) \in \mathbb{R}^{d} \tag{3}$$
式中$\text{LN}(\cdot)$代表层归一化操作。


**多头目标-历史交叉注意力**：在第$i$层，给定$q^{(i)}$和$\tilde{X}^{(i)}$，计算$h$头交叉注意力。令$d_{h}=d / h$，且
$$W_{Q}^{(i,r)},W_{K}^{(i,r)},W_{V}^{(i,r)}\in \mathbb {R}^{d\times d_{h}},\ W_{O}^{(i)}\in \mathbb {R}^{d\times d}.$$
对于第$r$个注意力头（$r \in \{1, \dots, h\}$），计算如下：
$$\alpha^{(i, r)}= \text{softmax}\left(\frac{q^{(i)} W_{Q}^{(i, r)}\left(\tilde{X}^{(i)} W_{K}^{(i, r)}\right)^{\top}}{\sqrt{d_{h}}}\right) \in \mathbb{R}^{1 \times L} \tag{4}$$

$$o^{(i, r)}=\alpha ^{(i, r)}\left(\tilde{X}^{(i)} W_{V}^{(i, r)}\right) \in \mathbb{R}^{1 \times d_{h}} \tag{5}$$
拼接各注意力头并进行投影变换：
$$o^{(i)}=\left[o^{(i, 1)}\| \cdots\| o^{(i, h)}\right] W_{O}^{(i)} \in \mathbb{R}^{d} \tag{6}$$
单层计算中，单个目标查询的计算开销为$O(L d h)$（与$L$呈线性关系），如果用自注意力机制，计算开销为$O(L^2 d h)$。

### 3.1.2 层堆叠与目标条件融合
---
堆叠$M$层交叉注意力层：通过目标条件融合方式更新$q^{(i+1)}$，公式如下：
$$q^{(i+1)}=\text{SwiGLUFFN}^{(i+1)}\left(\left[o^{(1)}\| \cdots\| o^{(i)} \| x_{t}\right] W_{C}^{(i+1)}\right) \tag{7}$$
其中$W_{C}^{(i+1)} \in \mathbb{R}^{(i+1)d \times d}$。经过$M$层计算后，将各层的注意力输出汇总得到：
$$Z_{\mathcal{H}}=\left[\begin{array}{c} o^{(1)} \\ \vdots \\ o^{(M)}\end{array}\right] \in \mathbb{R}^{M \times d} \tag{8}$$

### 3.1.3 预测头与目标函数
---
拼接所有层的注意力输出后压缩，得到最终的目标感知特征向量：
$$z=\text{SwiGLUFFN}\left(\left[o^{(1)}\| \cdots\| o^{(M)} \| x_{t}\right] W_{Z}\right),\ W_{Z} \in \mathbb{R}^{(M+1)d \times d} \tag{9}$$
令
$$X_{\text{mix}}=\text{concat}\left(z, \{u_{k}\}_{k=1}^{K}, \{c_{\ell}\}_{\ell=1}^{C}\right),$$
其中$\{u_{k}\}$为辅助用户侧特征向量（如用户画像/上下文特征），$\{c_{\ell}\}$为与同一目标视频$t$相关的候选侧特征向量（如内容/创作者多模态特征）。随后由RankMixer模块计算可得：
$$h = \text{RankMixer}(X_{\text{mix}}; \Theta),\ \hat{y} = \text{sigmoid}(w^\top h + b) \tag{10}.$$
模型优化的目标为二元交叉熵损失，其计算公式为：
$$\mathcal{L}_{\text{BCE}} = -y\log\hat{y} - (1-y)\log(1-\hat{y}) \tag{11}.$$

### 3.1.4 计算优化 ( 就一个小技巧 )
---
每层仅设置一个查询向量，设$X \in \mathbb{R}^{L \times d}$，$q \in \mathbb{R}^{1 \times d}$，且$d_h=d/h$。标准计算形式为：
$$\text{Attn}(q, X) = \text{softmax}\left( \frac{(qW_Q)(XW_K)^\top}{\sqrt{d_h}} \right) \cdot (XW_V) \tag{12}$$
该形式会对全部$L$个特征向量执行两次投影操作。通过重排计算顺序，可消去与序列长度$L$相关的投影操作：
$$u = (qW_Q)W_K^\top \in \mathbb{R}^{1 \times d}, \quad \alpha = \text{softmax}\left( \frac{uX^\top}{\sqrt{d_h}} \right) \in \mathbb{R}^{1 \times L} $$

其中$\boldsymbol{o} = (\alpha X)W_V \in \mathbb{R}^{1 \times d_h}$，且$W_Q, W_K, W_V \in \mathbb{R}^{d \times d_h}$。该计算方式与标准形式等价，即：
$$\text{Attn}(q, X)=\left(\underbrace{\text{softmax}\left(\frac{\left(\left(q W_{Q}\right) W_{K}^{\top}\right) X^{\top}}{\sqrt{d_{h}}}\right)}_{\alpha \in \mathbb{R}^{1 \times L}} X\right) W_{V}=(\alpha X) W_{V}\tag{13}$$
单个注意力头的计算开销为$O(d d_{h})+O(L d)+O(d d_{h})$；在$h$个注意力头的整体计算中，总开销为$O(L d h+d^{2})$，同时避免了生成任何维度为$L ×d_{h}$的中间张量。

## RLB （ Request Level Batching ）
请求级批处理（RLB）：消除用户侧的冗余计算，使得在生产环境预算约束下，扩展至数千长度的序列建模。
### 核心思想
RLB 将来自同一用户的 $m$ 个样本聚合  $B_{u}={(u, v_{k}, y_{k})}_{k=1}^{m}$。设 $\Phi_{user }(H)$ 表示用户/历史路径（所有目标共享）。通过 RLB，我们只需计算一次 $\Phi_{user }(H)$，并将其复用至所有目标 ${v_{k}}_{k=1}^{m}$。单用户损失与整体目标函数如下：
$$\mathcal{L}_{u}=\frac{1}{m} \sum_{k=1}^{m} \mathcal{L}_{BCE}\left(\hat{y}\left(u, v_{k}\right), y_{k}\right), \mathcal{L}=\frac{1}{|\mathcal{U}|} \sum_{u \in \mathcal{U}} \mathcal{L}_{u} \tag{14}$$

## 外推策略：稀疏训练，密集推理
训练过程中采用随机长度（Stochastic Length, SL）训练范式：
每个输入序列会被随机截断至长度 $L_{train} \in [L_{train}^{min}, L_{train}^{max}]$。通过序列稀疏度（sequence sparsity, SS）量化由此带来的效率提升，其定义为：
$$SS = \frac{\mathbb{E}\left[L_{train}\right]}{L_{train}^{max}} = \frac{L_{train}^{avg}}{L_{train}^{max}},$$
该指标反映了相对于最大训练长度的平均计算成本。

### 3.3.1 子序列选择策略
---
子序列选择过程包含两个步骤：（1）随机采样得到训练序列长度 $L_{train}$；（2）从完整的历史序列中筛选出需要保留的元素。

过程为：利用beta分布来确定序列长度：先确定序列长度的期望，然后依据${\beta}$分布的性质确定
$$\beta=\alpha \cdot \frac{L_{train }^{max }-L_{train }^{avg }}{L_{train }^{avg }-L_{train }^{min }} .$$
然后就可以采样$s$：
$$s \sim \text{Beta}\left(\alpha, \alpha \cdot \frac{L_{train }^{max }-L_{train }^{avg }}{L_{train }^{avg }-L_{train }^{min }}\right) .$$
$\alpha>0$要调整使接近U型分布,效果更好。训练长度为：
$$L_{train }^{raw }=L_{train }^{min }+s \cdot\left(L_{train }^{max }-L_{train }^{min }\right) . \tag{16}$$
最后取用户最近的$L_{train}$交互行为
### 3.3.2 批处理级负载均衡
---
为缓解变长序列引发的GPU负载不均衡问题，设计了一种批处理级负载均衡算子：该算子的执行分为两个阶段
1. 全局长度分配：对序列进行随机截断，使批次内所有序列的总长度保持在$B \cdot L_{train}^{avg}$附近。这一操作既保证了GPU的均衡利用率，又让计算图能够基于**平均序列长度**（而非最大序列长度）构建
2. 序列压缩：对序列进行压缩处理，使每个序列的长度精确等于$L_{train}^{avg}$。将较长序列中的多余令牌重新分配至较短序列，消除填充操作并降低内存与输入输出开销
3. 实现上述两步后，设计了不规则目标注意力机制，并基于经高度优化的通用矩阵乘法核心予以实现
## 总结
STCA是一种面向长序列的建模技术，用于处理用户行为长序列的建模与特征交互。核心思想是让TargetItem和序列物品计算注意力，而不让序列物品之间计算注意力。
提取出序列交叉特征后再输入到排序模型，如RankMixer中执行后续排序任务。



在实际应用中，一套性能优异的最优配置为：4层STCA编码器（融合SwiGLU激活函数与查询融合机制）搭配时间差特征、RLB请求级批处理机制，以及随机长度训练策略（小α值，训练平均序列长度≈2000），推理阶段采用10000的序列长度（外推比为5倍）。


| 配置项                | 取值/说明                     |
|-----------------------|------------------------------|
| STCA结构              | 4层，融合SwiGLU+跨层查询融合 |
| 训练平均序列长度      | ≈2000（小α值贝塔分布采样）|
| 推理序列长度          | 10000                        |
| 外推比                | 5倍                          |
| 系统优化手段          | RLB请求级批处理机制          |
## 疑问
和din很像，问了ai说din的MLP在长序列时会中间特征暴涨，为什么这是？

本质区别在于：DIN 对序列中每个行为的注意力计算是「逐元素单独做 MLP」，会产生L个独立的 MLP 中间特征张量；而 STCA 的交叉注意力是「对整个序列做结构化的张量运算」，所有中间特征均为统一形状的连续张量，无冗余且适配工业硬件的稀疏 / 分片优化（如 jagged tensors、模型并行）


# OneTrans RankMixer STCA总结
## 功能
**OneTrans：** 提取特征，序列特征和非序列特征交叉  
**STCA：**  长序列特征提取，序列与targetitem特征交叉  
**RankMixer：**  特征交互，输出多种排序指标
## 核心建模方式
**OneTrans：** 混合注意力，混合前馈网络，即不同特征用单独的模块  
**STCA：**  TargetItem与所有历史交互单独计算注意力，然后拼接混合  
**RankMixer：**  多头token混合与PFFN，特征交叉类似特征矩阵与转置相加
## 效率优化方式
**OneTrans：** 金字塔式剪枝，KV Cache等llm优化方法  
**STCA：**  单目标注意力，RLB，外推策略（稀疏训练，密集推理）   
**RankMixer：**  稀疏专家策略，特征交互不用计算注意力
## 输入处理方式
**OneTrans：** 通过统一 Tokenizer 将序列 / 非序列特征转为单一 token 序列，支持时间戳感知的多行为序列融合   
**STCA：** 仅聚焦序列特征与目标的交叉    
**RankMixer：**  支持分组式 / 自动拆分式非序列特征 token 化，依赖外部模块处理长序列

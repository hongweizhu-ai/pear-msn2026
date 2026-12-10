# PEAR · MSN 2026

**论文配套源代码 / Companion source code**

> Hongwei Zhu, Yong Wang, Ruizheng Huang, Yiao Liao, and Kexin Li.<br>
> **PEAR: PN-Informed Job-Representative PPO for Dependent-Job Scheduling in D2D Networks.**<br>
> [MSN 2026](https://ieee-msn.org/2026/), Poster Track · [CCF-C（计算机网络）](https://www.ccf.org.cn/Academic_Evaluation/CN/)

PEAR 研究设备间协同网络中的依赖任务调度。实现用定时有色 Petri 网表示运行状态，用图注意力网络编码，再由 PPO 策略选择作业代表动作。

```mermaid
flowchart LR
    A["D2D 仿真：依赖作业、设备与链路"] --> B["定时 Petri 网状态"]
    B --> C["图注意力编码"]
    C --> D["PPO 选择作业代表动作"]
    D --> A
```

| 入口 | 内容 |
| --- | --- |
| [PPO 调度](D2D/run_e4_on_policy_baseline.py) | PEAR 训练入口、采样与评估参数 |
| [Petri 网映射](D2D/src/E4/pn_graph.py) · [图编码](D2D/src/E4/pn_gat.py) | 仿真状态投影和图注意力编码 |
| [DQN 基线](D2D/run_e4_dqn_baseline.py) · [仿真模型](D2D/src/E4/model.py) | 对照方法与 D2D 仿真环境 |

## 查看运行入口

依赖：Python 3.10+、NumPy、SciPy、PyTorch。安装与目标环境匹配的 PyTorch 后可查看入口参数：

```bash
python -m pip install -r requirements.txt
python D2D/run_e4_on_policy_baseline.py --help
```

这里提供论文对应的源码与实验协议配置。正式训练和评估还需要与协议匹配的 Alibaba V2018/V2020 派生输入。仓库未随附数据、模型权重或运行产物。历史核心文件可用 `shasum -a 256 -c SOURCE_SHA256SUMS` 核对。

# Skill 科研使用指南

> 针对本项目（基于人型机器人的室内场景点云分割）的 skill 搭配工作流。
> 安装位置：`.opencode/skills/`（superpowers + andrej-karpathy-skills）；全局位置：`C:\Users\wlc20\.agents\skills\`（autoresearch）。

---

## 一、Skill 速查表

### 核心研究类（最常用）

| Skill | 作用 | 触发方式 |
|-------|------|---------|
| **autoresearch** | 自主迭代引擎：修改→验证→保留/回滚→重复，直到指标提升 | `$autoresearch` |
| **brainstorming** | 动手前先把想法变成设计文档，强制"先想后做" | 创建任何新功能前自动触发 |
| **writing-plans** | 把设计文档拆成可执行的实现计划 | brainstorming 结束后自动衔接 |
| **karpathy-guidelines** | 4 条编码铁律：先思考、最简、外科手术式修改、目标驱动 | 写/改代码时持续生效 |

### 质量保障类

| Skill | 作用 | 触发方式 |
|-------|------|---------|
| **systematic-debugging** | 系统化定位 bug 根因，避免"瞎猜瞎改" | 遇到 bug/训练异常时 |
| **test-driven-development** | 先写测试再写实现 | 实现新模块时 |
| **verification-before-completion** | 声称"完成"前必须跑验证命令 | 准备提交/写论文前 |
| **requesting-code-review** | 派子代理审查你的代码 | 重要改动后 |

### 流程管理类

| Skill | 作用 | 触发方式 |
|-------|------|---------|
| **executing-plans** | 按计划逐步执行，带检查点 | 有写好的计划时 |
| **subagent-driven-development** | 派多个子代理并行做独立任务 | 有多个独立子任务时 |
| **dispatching-parallel-agents** | 2+ 个独立任务并行调度 | 并行探索时 |
| **using-git-worktrees** | 隔离工作区，避免污染主分支 | 实验性改动时 |
| **finishing-a-development-branch** | 完成后决定合并/PR/清理 | 分支工作完成时 |

### autoresearch 子命令（科研利器）

| 子命令 | 科研用途 |
|--------|---------|
| `$autoresearch plan` | 把"提升 mIoU"这类目标转成可执行配置 |
| `$autoresearch` | **核心循环**：自动改代码→训练→看 mIoU→保留/回滚 |
| `$autoresearch debug` | 系统化排查训练崩溃/OOM/loss 爆炸 |
| `$autoresearch fix` | 批量修复类型错误/lint 报错 |
| `$autoresearch learn` | 自动生成/更新项目文档 |
| `$autoresearch predict` | 多专家视角分析代码瓶颈 |
| `$autoresearch reason` | 对主观问题（如"该用哪种注意力"）做多代理辩论 |

---

## 二、科研工作流：四种典型场景

### 场景 A —— 模型精度提升（最核心）

**目标**：把 mIoU 从 ~10.5% 提升到更高

```
brainstorming → writing-plans → autoresearch plan → autoresearch（循环）
```

**具体步骤**：

1. **brainstorming**（先想后做）
   - 触发方式：告诉我"我想改进模型精度"
   - 它会一次问一个问题：你想从哪方面改进？数据？架构？训练策略？
   - 输出：`docs/superpowers/specs/YYYY-MM-DD-model-improvement-design.md`

2. **writing-plans**（拆解计划）
   - brainstorming 结束后自动衔接
   - 把"加数据增强 + 换采样策略 + 调学习率"拆成有序步骤

3. **autoresearch plan**（配置迭代目标）
   ```
   $autoresearch plan
   Goal: 提升 S3DIS Area6 测试集 mIoU
   ```
   - 它会扫描你的项目，发现 `main.py eval` 能产出 mIoU
   - 帮你配置：Metric = mIoU 数值，Verify = `python main.py eval --model_path saved_models/best_model.pth`

4. **autoresearch**（自主迭代）
   ```
   $autoresearch
   Goal: 提升 S3DIS Area6 测试集 mIoU 至 15%
   Scope: train/config.py, models/PointTransformV3.py, preprocess/preprocess_utils.py
   Verify: python main.py eval --model_path saved_models/best_model.pth 2>&1 | grep mIoU
   Iterations: 10
   ```
   - 它会：改一个参数 → 训练 → 测 mIoU → 比 baseline 好→保留，差→回滚
   - 每次改动都是原子 commit，失败自动 `git revert`

**关键约束**：你的训练在 CPU 上较慢，建议用 `Iterations: 5` 小步快跑，或先用 `--sample_test` 快速验证。

---

### 场景 B —— 训练问题排查

**症状**：loss 不下降 / mIoU 为 0 / 训练崩溃

```
systematic-debugging → autoresearch debug
```

1. **systematic-debugging**：先找根因再改
   - 触发方式："训练 loss 突然变成 nan"
   - 它强制：先复现 → 二分定位 → 找最小触发集 → 才动手修

2. **autoresearch debug**：自动 bug 狩猎循环
   ```
   $autoresearch debug
   Issue: 训练第 30 epoch 后 loss 变 nan
   Scope: train/train.py, models/PointTransformV3.py
   ```

---

### 场景 C —— 论文/综述撰写（已完成一次）

**目标**：写相关工作章节、整理实验对比

```
brainstorming → writing-plans → dispatching-parallel-agents（并行检索）
```

- **brainstorming**：明确综述主题范围、输出形式
- **writing-plans**：拆成 6 主题 × 每主题 3-5 篇
- **dispatching-parallel-agents**：派 6 个子代理并行检索 6 个主题（正是本次调研所用模式）
- **autoresearch reason**：对"本课题创新点是什么"这类主观问题做多代理辩论收敛

---

### 场景 D —— 代码审查与投稿前检查

**目标**：提交毕设前确保代码质量

```
requesting-code-review → receiving-code-review → verification-before-completion
```

1. **requesting-code-review**：派审查子代理读 `models/PointTransformV3.py`、`train/train.py`，找问题
2. **receiving-code-review**：收到反馈后逐条技术验证，不盲从
3. **verification-before-completion**：声称"训练完成"前必须跑：
   ```
   python main.py eval --model_path saved_models/best_model.pth
   ```
   确认 mIoU 数值真实存在再写进论文

---

## 三、Karpathy 4 铁律在科研中的体现

| 铁律 | 科研场景落地 |
|------|------------|
| **先思考再编码** | 改超参前先说清假设："我猜 lr 太大导致 loss 震荡" |
| **最简优先** | 别一次改 5 个超参，一次改 1 个才能归因 |
| **外科手术式修改** | 调 d_model 时别顺手"优化"采样代码，避免混淆变量 |
| **目标驱动** | "把 mIoU 提到 15%" 而非 "让模型更好" |

autoresearch 的"一次一个原子改动 + 自动回滚"机制天然符合这 4 条。

---

## 四、对你项目的推荐启动顺序

按你当前毕设进度（已有可运行模型 + 综述已写），建议：

1. **先跑一次 baseline 评估**确认当前真实 mIoU
   ```
   python main.py eval --model_path saved_models/best_model.pth
   ```

2. **用 autoresearch plan 配置改进目标**
   ```
   $autoresearch plan
   Goal: 提升 S3DIS Area6 mIoU 到 15%
   ```
   它会帮你把 `python main.py eval` 的输出解析成可比较的数值指标。

3. **小步 autoresearch 迭代**（CPU 慢，先 5 轮试水）
   ```
   $autoresearch
   Goal: 提升 mIoU 到 15%
   Iterations: 5
   ```
   每轮它会改一个东西（如加 dropout、调 lr、加数据增强），训练后测 mIoU，好就留，差就回滚。

4. **遇到问题**用 systematic-debugging，**投稿前**用 verification-before-completion + requesting-code-review。

---

## 五、注意事项

- autoresearch 默认用 git commit 记录每次实验，需要项目是 git 仓库（你的项目目前不是）。建议先 `git init`。
- CPU 训练慢，autoresearch 每轮要跑完整训练+评估，建议用小 `Iterations` 或先在 `--sample_test` 模式验证改动方向。
- brainstorming 有"硬门"：在它完成设计并经你批准前，不会写任何代码——这是刻意为之，避免过早实现。
- 多个 skill 会自动链式触发：brainstorming → writing-plans → executing-plans，无需手动切换。

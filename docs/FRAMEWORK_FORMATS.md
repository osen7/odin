# 非 verl / Megatron 框架的训练进度日志格式

> **目的**：回答 Odin 的 logtail 对 DeepSpeed / FSDP / ColossalAI / MindSpore / Paddle 能不能解析、关键行长什么样、值不值得适配。
>
> **纪律**：每一个格式都带源码或官方文档链接；查不到的写“未查到”，不写印象正则。源码行号对应下面写的 git tag，不是 `master`。
>
> **边界**：本集群宿主机没有这些框架（`python3 -c "import deepspeed/colossalai/mindspore/paddle"` 全部 `ModuleNotFoundError`，torch 也没有），也**没有在集群上跑过**它们。除 verl / Megatron 外，最后一列全部是**未验证**。

## 结论

| 框架 | 能否解析 | 关键行的真实格式 | 来源 | 本集群验证 |
|---|---|---|---|---|
| verl | 能（已实现） | `(Trainer pid=…, ip=…) step:238 - training/global_step:238 - actor/loss:… - actor/grad_norm:… - actor/lr:…` | [`pkg/logtail/parse.go`](../pkg/logtail/parse.go) `#L98-L149` | 已验证 |
| Megatron-LM | 能（已实现；版本差异见 §4） | `[ts] iteration N/M … consumed samples: … … learning rate: … … lm loss: … … grad norm: …` | [`training.py`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.1/megatron/training/training.py#L4074-L4112) | 已验证（既有 parser） |
| DeepSpeed（ZeRO / DeepSpeedEngine） | 能，但**默认不打印**（≥0.16.0） | `[ts] [INFO] [logging.py:129:log_dist] [Rank 0] step=10, skipped=0, lr=[…], mom=[[0.9, 0.98]]` | [`engine.py`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L4069-L4072) | 未验证 |
| DeepSpeed（PipelineEngine） | 能，但**默认不打印** | `steps: 10 loss: 2.3456 iter time (s): 0.123 samples/sec: 45.678` | [`pipe/engine.py`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/pipe/engine.py#L377-L387) | 未验证 |
| FSDP / PyTorch 原生 | **不能**：没有标准格式 | 无。PyTorch 不带 trainer，FSDP 只是 module wrapper；官方 FSDP2 教程的训练循环一行日志都没有 | [`fully_sharded_data_parallel.py`](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/fsdp/fully_sharded_data_parallel.py#L117-L136) | 未验证 |
| ColossalAI | **不能**：现代 `Booster` 没有训练循环 | 无。只有已归入 `legacy/` 的旧 Trainer 打 epoch 级汇总行 | [`booster.py`](https://github.com/hpcaitech/ColossalAI/blob/v0.5.1/colossalai/booster/booster.py#L33-L62) | 未验证 |
| MindSpore | 能，但要显式挂 `LossMonitor` | `epoch: 1 step: 1, loss is 2.3025851` | [`_loss_monitor.py`](https://github.com/mindspore-ai/mindspore/blob/v2.11.0/mindspore/python/mindspore/train/callback/_loss_monitor.py#L92) | 未验证 |
| Paddle（核心） | **不能**：只有进度条 / 每 epoch 一行 | 无 step 日志；`verbose=1` 是进度条，`verbose=2` 是每 epoch 一行 | [paddle.Model 文档](https://www.paddlepaddle.org.cn/documentation/docs/en/api/paddle/Model_en.html) | 未验证 |
| PaddleNLP `Trainer`（上层库，不是 Paddle 核心） | 勉强能，但不是框架契约 | `loss: 2.3, learning_rate: 5e-05, global_step: 10`（tqdm 开着时只进进度条） | [`trainer_callback.py`](https://github.com/PaddlePaddle/PaddleNLP/blob/v3.0.0-beta4/paddlenlp/trainer/trainer_callback.py#L512-L519) | 未验证 |

一句话：

- **有稳定、可解析 step 行的**：verl、Megatron-LM、DeepSpeed（两种行）、MindSpore（`LossMonitor`）。
- **明确没有标准格式的**：FSDP / PyTorch 原生、ColossalAI、Paddle 核心。这三者只能靠用户自定义打印，**无法通用适配**。
- **最值得适配的是 DeepSpeed**，理由见 §6。

---

## 1. DeepSpeed（ZeRO）

### 1.1 真正的 step 日志：`DeepSpeedEngine._report_progress`

DeepSpeed 的 `DeepSpeedEngine`（ZeRO 走的就是它）每 `steps_per_print` 个优化器步打一行。格式化只有一句：

```python
# deepspeed/runtime/engine.py @ v0.20.3, L4069-L4072
def _report_progress(self, step):
    lr = self.get_lr()
    mom = self.get_mom()
    log_dist(f"step={step}, skipped={self.skipped_steps}, lr={lr}, mom={mom}", ranks=[0])
```

来源：[`deepspeed/runtime/engine.py#L4069-L4072`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L4069-L4072)

同一段代码在旧版本里逐字相同：

| tag | `_report_progress` | 证据 |
|---|---|---|
| v0.9.5 | L2212-L2215 | [`engine.py#L2212-L2215`](https://github.com/microsoft/DeepSpeed/blob/v0.9.5/deepspeed/runtime/engine.py#L2212-L2215) |
| v0.14.5 | L2368-L2371 | [`engine.py#L2368-L2371`](https://github.com/microsoft/DeepSpeed/blob/v0.14.5/deepspeed/runtime/engine.py#L2368-L2371) |
| v0.18.2 | L2702-L2705 | [`engine.py#L2702-L2705`](https://github.com/microsoft/DeepSpeed/blob/v0.18.2/deepspeed/runtime/engine.py#L2702-L2705) |
| v0.20.3 | L4069-L4072 | 上面 |

实际落到 stdout 的一行还带 logger 前缀和 rank 前缀：

```text
[2024-11-12 14:27:51,794] [INFO] [logging.py:129:log_dist] [Rank 0] step=0, skipped=0, lr=[np.float64(1.6666666666666667e-09)], mom=[[0.9, 0.98]]
```

这是一个真实生产日志样本（HuggingFace 上的训练日志 diff）：[`logs/train.17.log`](https://huggingface.co/espnet/owls_4B_180K_intermediates/commit/58957651a54b25ba409027737cb7ad73ed9b7511.diff?file=logs%2Ftrain.17.log)。它同时证明了两件事：`lr` 是**列表**，元素可能是 `np.float64(...)`；`mom` 对 Adam 是**嵌套列表** `[[β1, β2]]`。

前缀格式来自：

```python
# deepspeed/utils/logging.py @ v0.20.3, L39-L40
formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] "
                              "[%(filename)s:%(lineno)d:%(funcName)s] %(message)s")
```

来源：[`deepspeed/utils/logging.py#L39-L40`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/utils/logging.py#L39-L40)；`[Rank 0]` 由 `log_dist` → `get_dist_msg` 加，见 [`logging.py#L86-L123`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/utils/logging.py#L86-L123)（未初始化分布式时是 `[Rank -1]`）。

### 1.2 各字段怎么来的

| 字段 | 来源 | 说明 |
|---|---|---|
| `step` | `self.global_steps + 1`，调用点 [`engine.py#L3822-L3825`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L3822-L3825) | 已完成优化器步数（含当前步）。初始化时另外直接调 `_report_progress(0)`，见 [`engine.py#L738`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L738)，所以**会出现 `step=0`，它不是训练步** |
| `skipped` | `self.skipped_steps` | 因 overflow 被跳过的优化器更新次数（配置文档原话："number of skipped optimizer updates (likely due to overflows in mixed-precision training)"，[`config-json.md#L1337-L1343`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/docs/_pages/config-json.md#L1337-L1343)） |
| `lr` | `get_lr()` → `_get_optimizer_param("lr")`，[`engine.py#L4039-L4058`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L4039-L4058) | `_get_optimizer_param` 返回 **list**（每个 param group 一个），所以打印成 `[0.0001]` 或 `[np.float64(...)]` |
| `mom` | `get_mom()`，[`engine.py#L4063-L4066`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L4063-L4066) | SGD/RMSprop 打 `[momentum]`；Adam 系打 betas 的嵌套 list `[[0.9, 0.98]]` |

### 1.3 loss / grad_norm 呢？——**这条线里没有**

`_report_progress` 只拼 `step / skipped / lr / mom` 四个字段。DeepSpeed 引擎里没有把 `loss` 或 `grad_norm` 放进进度行的代码：

- `v0.18.2` 源码里逐行查 `_report_progress` 和训练循环：`loss` 只出现在初始化期的 `Creating fp16 optimizer with dynamic loss scale` 一类日志，不是每步日志（`deepspeed/runtime/engine.py`；`fp16/loss_scaler.py:249` 的 `Iter {} loss scale: {}` 是调试函数，不在训练循环里）。
- `v0.20.3` 的 `_report_progress` 同上；`grad_norm` 只保存在 `self._global_grad_norm`（[`engine.py#L1499-L1510`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L1499-L1510)），没有打印。

所以：**DeepSpeedEngine（ZeRO / 数据并行）自身不打 loss，也不打 grad_norm**。用户看到的 `loss: ...` 往往来自上层训练脚本（Megatron-DeepSpeed 的 iteration 行、用户自己的 `print`、或 wandb）。唯一的例外是 pipeline parallel 的 `PipelineEngine`，见 §1.5。

### 1.4 什么时候才打：`steps_per_print` 与日志级别（两个坑）

触发点：

```python
# deepspeed/runtime/engine.py @ v0.20.3, L3822-L3825
if self.steps_per_print() is not None:
    report_progress = self.global_rank == 0 if self.global_rank else True
    if report_progress and (self.global_steps + 1) % self.steps_per_print() == 0:
        self._report_progress(self.global_steps + 1)
```

来源：[`engine.py#L3822-L3825`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/engine.py#L3822-L3825)

**坑 1：默认值变过。**

| tag | `STEPS_PER_PRINT_DEFAULT` | 证据 |
|---|---|---|
| v0.14.5 | `10` | [`constants.py#L80`](https://github.com/microsoft/DeepSpeed/blob/v0.14.5/deepspeed/runtime/constants.py#L80) |
| v0.15.0 | `10` | [`constants.py#L80`](https://github.com/microsoft/DeepSpeed/blob/v0.15.0/deepspeed/runtime/constants.py#L80) |
| v0.16.0 | `None` | [`constants.py#L80`](https://github.com/microsoft/DeepSpeed/blob/v0.16.0/deepspeed/runtime/constants.py#L80) |
| v0.18.2 | `None` | [`constants.py#L82`](https://github.com/microsoft/DeepSpeed/blob/v0.18.2/deepspeed/runtime/constants.py#L82) |
| v0.20.3 | `None` | [`constants.py#L45-L46`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/constants.py#L45-L46) |

**官方文档仍写默认 10**（[`config-json.md#L1337-L1343`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/docs/_pages/config-json.md#L1337-L1343)），与 v0.16.0 起的源码不符。**以源码为准**；要用必须显式在 config 里写 `"steps_per_print": N`。

**坑 2：日志级别。**

- v0.14.5 / v0.16.0：`logger = LoggerFactory.create_logger(name="DeepSpeed", level=logging.INFO)`（[v0.14.5 L50](https://github.com/microsoft/DeepSpeed/blob/v0.14.5/deepspeed/utils/logging.py#L50)、[v0.16.0 L82](https://github.com/microsoft/DeepSpeed/blob/v0.16.0/deepspeed/utils/logging.py#L82)），`log_dist` 用 INFO，能打出来。
- v0.18.2 / v0.20.3：默认 `level=logging.WARNING`（[v0.18.2 L61](https://github.com/microsoft/DeepSpeed/blob/v0.18.2/deepspeed/utils/logging.py#L61)、[v0.20.3 L61](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/utils/logging.py#L61)），`log_dist` 的 INFO 默认被吞。
- 用 `deepspeed` 启动器时，`--log_level` 默认 `info`，会把它抬起来（[`launcher/runner.py#L197-L202`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/launcher/runner.py#L197-L202)、[`runner.py#L444`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/launcher/runner.py#L444)）；用 `torchrun` / `python` 直接起，则停在 WARNING，**即使设了 `steps_per_print` 也看不到**（除非用户自己调 `set_log_level_from_string("info")`，[`logging.py#L193-L205`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/utils/logging.py#L193-L205)）。

结论：解析器要能处理这行，但**不能假设它默认存在**。

### 1.5 PipelineEngine 是另一种行（有 loss）

`deepspeed/runtime/pipe/engine.py` 的 pipeline 训练走另一条打印，用 `print()`（无 logger 前缀）：

```python
# deepspeed/runtime/pipe/engine.py @ v0.20.3, L377-L387
if self.steps_per_print() is not None and self.global_steps % self.steps_per_print() == 0:
    if self.global_rank == 0:
        elapsed = self.timers(TRAIN_BATCH_TIMER).elapsed_total(reset=True) / 1000.0
        iter_time = elapsed / self.steps_per_print()
        tput = self.train_batch_size() / iter_time
        log_str = f'steps: {self.global_steps} loss: {self.agg_train_loss:0.4f} '
        if self.agg_additional_losses is not None:
            for loss_name, loss_value in self.agg_additional_losses.items():
                log_str += f'{loss_name}: {loss_value.item():0.4f} '
        log_str += f'iter time (s): {iter_time:0.3f} samples/sec: {tput:0.3f}'
        print(log_str)
```

来源：[`deepspeed/runtime/pipe/engine.py#L377-L387`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/pipe/engine.py#L377-L387)

它**有 loss、iter time、samples/sec，没有 lr / skipped / grad_norm**。`steps:` 是 `global_steps`（在 `_take_model_step` 里递增，[`pipe/engine.py#L1218`](https://github.com/microsoft/DeepSpeed/blob/v0.20.3/deepspeed/runtime/pipe/engine.py#L1218)），在 `train_batch` 末尾按 `global_steps % N == 0` 打，所以 `steps:` 是**已完成的 batch 数**。这只覆盖 pipeline parallel 的用法，ZeRO 数据并行不走这里。

### 1.6 建议正则（已用 Go 对这两种行形状验证）

```go
// DeepSpeedEngine（ZeRO / 数据并行）
// 对应 engine.py L4072: step={step}, skipped={skipped}, lr={lr}, mom={mom}
reDeepSpeedStep = regexp.MustCompile(`\bstep=(\d+), skipped=(\d+), lr=(.+?), mom=(.+)$`)

// PipelineEngine
// 对应 pipe/engine.py L382-L386
reDeepSpeedPipe = regexp.MustCompile(`\bsteps: (\d+) loss: ([-+0-9.eE]+)(?: .*?)? iter time \(s\): ([0-9.]+) samples/sec: ([0-9.]+)`)
```

用 `lr=(.+?), mom=` 而不是按逗号切，是因为 `lr` 列表里本身有逗号（`[np.float64(1e-9), np.float64(2e-9)]`）；`mom` 用 `.+` 收尾，因为 `[[0.9, 0.98]]` 里也有逗号。

验证记录（临时 Go test，已删除，不留在仓库）：

```text
step=10 skipped=0 lr="[np.float64(1.6666666666666667e-09)]" mom="[[0.9, 0.98]]"
step=20 skipped=3 lr="[0.0001]" mom="[[0.9, 0.98]]"
steps=10 loss=2.3456 iter=0.123 tput=45.678
steps=10 loss=2.3456 iter=0.123 tput=45.678   // 中间夹 additional loss 也能匹配
```

**限制**：`step=0` 是初始化行，必须丢掉；这行没有总步数、没有 token 数、没有 loss/grad_norm，`StepLine.Total/Tokens` 只能是 0。

---

## 2. FSDP / PyTorch 原生

### 2.1 PyTorch 本身不打训练进度日志

PyTorch 没有 trainer，FSDP 是一个 `nn.Module` wrapper：

```python
# torch/distributed/fsdp/fully_sharded_data_parallel.py @ v2.9.0, L117-L136
class FullyShardedDataParallel(nn.Module, _FSDPState):
    """A wrapper for sharding module parameters across data parallel workers.
    ...
        >>> sharded_module = FSDP(my_module)
        >>> optim = torch.optim.Adam(sharded_module.parameters(), lr=0.0001)
        >>> x = sharded_module(x, y=3, z=torch.Tensor([1]))
        >>> loss = x.sum()
        >>> loss.backward()
        >>> optim.step()
```

来源：[`fully_sharded_data_parallel.py#L117-L136`](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/fsdp/fully_sharded_data_parallel.py#L117-L136)。docstring 的示例里 forward / backward / `optim.step()` 都是**用户自己调用**，没有任何 step 日志。

官方 FSDP2 教程的训练循环更直接——整个循环没有任何打印：

```python
# https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
for _ in range(epochs):
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    loss = model(x).sum()
    loss.backward()
    optim.step()
    optim.zero_grad()
```

来源：[Getting Started with Fully Sharded Data Parallel (FSDP2)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

`torchrun` 只是启动器：把 `torch.distributed.run` 包成命令行入口，负责起进程/rendezvous，不负责训练循环，也没有 step 日志。来源：[torchrun 文档](https://docs.pytorch.org/docs/2.15/elastic/run.html)（"torchrun is a python console script to the main module torch.distributed.run … spawning up multiple processes"）。

**结论：FSDP / PyTorch 原生没有标准训练进度日志格式。**

### 2.2 常见的“用户侧”输出，都不是可依赖的格式

| 方式 | 实际输出 | 为什么不能通用解析 |
|---|---|---|
| `tqdm(enumerate(loader))` | 终端进度条，用 `\r` 原地刷新，写到 stderr | 不是换行分隔的日志行；非 TTY 时行为又不同。见 [tqdm 文档](https://tqdm.github.io/docs/tqdm/) |
| `wandb.log({"loss": loss}, step=step)` | 发到 wandb 服务/本地文件 | 键名和 step 由用户决定，stdout 里通常什么都没有。见 [`wandb.log`](https://docs.wandb.ai/ref/python/log/) |
| 用户自己 `print(f"step {step} loss {loss:.4f}")` | 任意 | 格式随代码变；Odin 现有 `Generic` parser 能兜住 `step 10` 这种，但**拿不到 loss**（Generic 只解析 step），除非用户按 Megatron/verl 的键值形状打印 |

**只能靠用户自定义打印，无法通用适配。** 如果以后要支持，正确做法不是加 FSDP parser，而是给用户一个 **推荐打印格式**（例如 `step=N loss=X`），再用现成的 `Generic` 收；不要为“FSDP”编一个格式。

---

## 3. ColossalAI / MindSpore / Paddle

### 3.1 ColossalAI：没有

现代 `Booster` 只包 forward/backward/step，训练循环由用户写，docstring 里明确是 pseudocode：

````python
# colossalai/booster/booster.py @ v0.5.1, L33-L62
class Booster:
    """
    Booster is a high-level API for training neural networks. It provides a unified interface for
    training with different precision, accelerator, and plugin.

    ```python
    # Following is pseudocode

    colossalai.launch(...)
    ...
    for epoch in range(max_epochs):
        ...
        booster.backward(loss, optimizer)
        optimizer.step()
    ```
    """
````

来源：[`booster.py#L33-L62`](https://github.com/hpcaitech/ColossalAI/blob/v0.5.1/colossalai/booster/booster.py#L33-L62)

在 v0.5.1 的 `colossalai/` 包里搜 `logger.info.*step` / `print(...step...)`，唯一像训练进度的只有 **legacy** trainer 的 epoch 汇总：

```python
# colossalai/legacy/trainer/hooks/_log_hook.py @ v0.5.1, L255
self.logger.info(f"[Epoch {trainer.cur_epoch} / Train]: {msg} | #steps/epoch = {trainer.steps_per_epoch}")
```

来源：[`_log_hook.py#L255`](https://github.com/hpcaitech/ColossalAI/blob/v0.5.1/colossalai/legacy/trainer/hooks/_log_hook.py#L255)。它在 `legacy/` 下、按 epoch 打，不是现代 `Booster` API，也不是 step 行。

**结论：没有稳定的、可解析的训练进度日志格式。**

### 3.2 MindSpore：有，`LossMonitor` 的格式是固定的

`Model.train(..., callbacks=LossMonitor())` 在每个 step 结束打一行：

```python
# mindspore/python/mindspore/train/callback/_loss_monitor.py @ v2.11.0, L74-L92
cur_epoch_num = cb_params.get("cur_epoch_num", 1)
loss = _handle_loss(cb_params.net_outputs)
...
cur_step_in_epoch = (cb_params.cur_step_num - 1) % cb_params.batch_num + 1
...
if self._per_print_times != 0 and (cb_params.cur_step_num - self._last_print_time) >= self._per_print_times:
    self._last_print_time = cb_params.cur_step_num
    print("epoch: %s step: %s, loss is %s" % (cur_epoch_num, cur_step_in_epoch, loss), flush=True)
```

来源：[`_loss_monitor.py#L74-L92`](https://github.com/mindspore-ai/mindspore/blob/v2.11.0/mindspore/python/mindspore/train/callback/_loss_monitor.py#L74-L92)；API 文档：[`mindspore.train.LossMonitor`](https://www.mindspore.cn/docs/en/master/api_python/train/mindspore.train.LossMonitor.html)。

字段含义（都能从源码确认）：

- `epoch`：当前 epoch，从 1 开始。
- `step`：**epoch 内**的 step（`(cur_step_num - 1) % batch_num + 1`），每个 epoch 归零；**不是全局 step**。
- `loss`：`_handle_loss` 把 Tensor 转成 `float(np.mean(loss.asnumpy()))`（[`_callback.py#L593-L604`](https://github.com/mindspore-ai/mindspore/blob/v2.11.0/mindspore/python/mindspore/train/callback/_callback.py#L593-L604)），所以通常是普通浮点数；tuple 输出时可能带括号。
- `per_print_times=1` 默认每步打；设为 0 关闭。sink mode 下在“最近的 step”打（文档原文），时序与真实 step 不完全对齐。
- 这个回调里**没有 rank 判断**，数据并行时每张卡都会打同一行，消费端要按 `(epoch, step)` 去重。

建议正则：

```go
// 注意：step 是 epoch 内计数，不能当全局 step
reMindSporeStep = regexp.MustCompile(`^epoch: (\d+) step: (\d+), loss is (.+)$`)
```

限制：没有总 step 数、没有全局 step、没有 grad_norm/lr；只能回答“当前 epoch 内走到第几步、loss 多少”。

### 3.3 Paddle：核心没有；PaddleNLP 有，但不是框架契约

`paddle.Model.fit` 的 `verbose` 语义（官方文档原文）：

> `verbose` (int, optional) – The verbosity mode, should be 0, 1, or 2. 0 = silent, 1 = progress bar, 2 = one line per epoch. Default: 2.

来源：[paddle.Model 文档](https://www.paddlepaddle.org.cn/documentation/docs/en/api/paddle/Model_en.html)

也就是说：**Paddle 核心只有进度条或每 epoch 一行，没有 per-step 日志**。进度条是终端控制字符，不是换行分隔的日志行。

PaddleNLP 的 `Trainer`（另一个库）通过 callback 打日志：

```python
# paddlenlp/trainer/trainer_callback.py @ v3.0.0-beta4, L512-L519 (ProgressCallback)
def on_log(self, args, state, control, logs=None, **kwargs):
    if state.is_local_process_zero and self.training_bar is not None:
        _ = logs.pop("total_flos", None)
        if type(logs) is dict:
            logs_str = ", ".join(f"{k}: {v}" for k, v in logs.items())
        else:
            logs_str = str(logs)
        logger.info(logs_str)

# L535-L539 (PrinterCallback)
def on_log(self, args, state, control, logs=None, **kwargs):
    _ = logs.pop("total_flos", None)
    if state.is_local_process_zero:
        if type(logs) is dict:
            logger.info(", ".join(f"{k}: {v}" for k, v in logs.items()))
```

来源：[`trainer_callback.py#L512-L519`](https://github.com/PaddlePaddle/PaddleNLP/blob/v3.0.0-beta4/paddlenlp/trainer/trainer_callback.py#L512-L519)、[`#L535-L539`](https://github.com/PaddlePaddle/PaddleNLP/blob/v3.0.0-beta4/paddlenlp/trainer/trainer_callback.py#L535-L539)。v2.8.1 是同样的实现（L511-L518 / L531-L535），但这是**库的实现细节**，不是 Paddle 的日志契约：`Trainer.log()` 只是把 `logs` 交给 callback（[`trainer.py#L3051`](https://github.com/PaddlePaddle/PaddleNLP/blob/v3.0.0-beta4/paddlenlp/trainer/trainer.py#L3051)），键的顺序、是否走 tqdm、是否打这行都取决于 callback 配置和版本。

可能的一行长这样（键来自 `_maybe_log_save_evaluate` 的 `logs` 字典，`loss` / `learning_rate` / `global_step` 是其中三个）：

```text
loss: 2.345, learning_rate: 5e-05, global_step: 10
```

**结论：Paddle 核心没有标准格式；PaddleNLP 的这行不建议作为通用适配目标**（它是上层库、随版本/回调变化、tqdm 模式下还不出现）。

---

## 4. Megatron 的版本差异

现有 parser 的假设（[`pkg/logtail/parse.go#L245-L280`](../pkg/logtail/parse.go)）：

```go
reMegatronIter = regexp.MustCompile(`\biteration\s+(\d+)\s*/\s*(\d+)`)
// 且要求行里含 "consumed samples" 或 "elapsed time per iteration"
```

> 先澄清“已验证”的含义：本集群的 verl 日志里**没有**原生 Megatron `iteration` 行（verl 的 console logger 打的是 `step:` 行；`pkg/logtail/parse_train_test.go:58-62` 的注释明确写了这一点）。现有 parser 的 fixture 是按 Megatron 的输出模板构造的。下表把它标成“已验证”，指的是**既有实现已按安装版本核对过**，不是“本集群抓到过原生行”；这次新增的版本比对也仍然属于源码核对。

把四个 tag 的 `training.py` 拉下来逐段比对，结论是：**`iteration N/M` 和 `lm loss` / `grad norm` 这些键没变；变的是前缀、样本计数字段、以及若干可选字段。**

| tag | 文件 | 时间戳前缀 | iteration 行 | `consumed samples` | 其他变化 |
|---|---|---|---|---|---|
| v2.6 | `megatron/training.py` | **无** | `iteration N/M`（前导空格） | `consumed samples: N` | 有 `loss scale`、`grad norm`、`num zeros`、`params norm`、skipped/nan |
| core_v0.12.0 | `megatron/training/training.py` | ` [YYYY-MM-DD HH:MM:SS]`（秒） | 同上 | `consumed samples: N` | 出现 `skipped samples`（>0 时）、`throughput per GPU`（可选）、`decoupled learning rate`（可选） |
| core_v0.15.3 | 同上 | ` [YYYY-MM-DD HH:MM:SS]`（秒） | 同上 | `consumed samples: N` | 出现 `energy per GPU` / `power per GPU`（可选）、RL sequence packing 信息（可选） |
| core_v0.20.1 | 同上 | ` [YYYY-MM-DD HH:MM:SS.ffffff]`（**微秒**） | 同上 | **可能是 `consumed samples: a/b (p%)`** | `learning rate` 在 0.20.1 是 `if learning_rate is not None` 才打；`log_interval` 从 `args` 移到 `cfg.logger`；首步无条件打印（`or is_first_iteration`） |

逐条来源：

- v2.6：[`megatron/training.py#L555-L585`](https://github.com/NVIDIA/Megatron-LM/blob/v2.6/megatron/training.py#L555-L585)（`log_string = ' iteration...'`，无时间戳；`print_rank_last` 在 L585）
- core_v0.12.0：[`training.py#L1533-L1569`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.0/megatron/training/training.py#L1533-L1569)（L1533 时间戳，L1534 iteration，L1536 consumed samples，L1551 learning rate，L1567 loss scale，L1568-L1569 grad norm）
- core_v0.15.3：[`training.py#L1591-L1652`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.3/megatron/training/training.py#L1591-L1652)（L1591 时间戳，L1592 iteration，L1593 consumed samples，L1620 learning rate，L1638 loss scale，L1639-L1640 grad norm，L1652 `print_rank_last`）
- core_v0.20.1：[`training.py#L4074-L4112`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.1/megatron/training/training.py#L4074-L4112)（L4074 微秒时间戳，L4075 iteration，L4076-L4083 百分比形式的 consumed samples，L4110-L4112 条件 learning rate）

### 4.1 0.20.1 的 `consumed samples` 百分比形式

```python
# megatron/training/training.py @ core_v0.20.1, L4076-L4083
if args.train_samples:
    log_string += ' consumed samples: {:12d}/{:12d} ({:.2f}%) |'.format(
        args.consumed_train_samples,
        args.train_samples,
        args.consumed_train_samples / args.train_samples * 100,
    )
else:
    log_string += ' consumed samples: {:12d} |'.format(args.consumed_train_samples)
```

来源：[`training.py#L4076-L4083`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.1/megatron/training/training.py#L4076-L4083)

**影响**：任何写成 `consumed samples:\s*(\d+)\s*\|` 的正则，在 0.20.1 且设置了 `train_samples` 时会**匹配失败**。现有 Odin parser 只拿它做“是不是 Megatron 行”的 guard（`strings.Contains`），不解析数字，所以不受影响——这也说明当初不解析它是对的。

### 4.2 稳定不变的部分

- `' iteration {:8d}/{:8d} |'` 四个版本逐字相同（前导空格也一样）。
- `loss scale:`、`grad norm:`、`number of skipped iterations:`、`number of nan iterations:` 都在；`grad norm` 始终是 `if grad_norm is not None` 才打。
- `lm loss` 这个键不在 `training.py` 里，是 `loss_dict` 的键，由 `pretrain_gpt.py` 产生：`report = {'lm loss': ...}`（[`pretrain_gpt.py#L266`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.1/pretrain_gpt.py#L266)）。非 GPT 模型可能用别的键（如 `mtp loss`），所以 parser 只白名单 `lm loss` 是合理的，但要知道它覆盖的是 GPT 预训练。
- 打印函数是 `print_rank_last(log_string)`（0.20.1 [L4173](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.1/megatron/training/training.py#L4173)），定义在 [`common_utils.py#L587-L593`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.1/megatron/training/utils/common_utils.py#L587-L593)：分布式初始化后**只有最后一个 rank 打印**。

### 4.3 对现有 parser 的实测

按 0.20.1 的输出形状构造一行（`consumed samples` 带百分比、时间戳带微秒）跑现有 `ParseLine`，结果：

```text
seq=megatron step=5 total=10
rest="consumed samples: 512/1000 (51.20%) | elapsed time per iteration (ms): 812.3 | ..."
train=[{train.lr 1e-06} {train.loss 1.234567} {train.loss_scale 65536} {train.grad_norm 0.123}]
```

即：**现有正则和 guard 在 0.20.1 上仍然工作**，不需要改。版本差异里真正需要记住的只有两条：

1. 不要解析 `consumed samples` 的数字（0.20.1 会变成 `a/b (p%)`）。
2. `learning rate` 在 0.20.1 可能缺（`learning_rate is None` 的 rank/阶段），解析 metrics 时按“有就取、没有就跳过”处理——现有 `megatronTrainMetrics` 正是这么做的。

---

## 5. 为什么这些结论可信

- 所有源码行号都来自**具体 tag** 的源码，不是 `master` 记忆：DeepSpeed 用 `v0.9.5 / v0.14.5 / v0.15.0 / v0.16.0 / v0.18.2 / v0.20.3`，Megatron 用 `v2.6 / core_v0.12.0 / core_v0.15.3 / core_v0.20.1`。
- DeepSpeed 的 `steps_per_print` 默认值、logger 级别、`_report_progress` 字符串，都在对应 tag 的文件里逐行核对过；文档与源码冲突时（默认 10 vs None），以源码为准并同时给出两边链接。
- 建议的两个 DeepSpeed 正则、一个 MindSpore 正则、以及现有 Megatron parser 对 0.20.1 行的行为，都在本机用 Go `regexp` / `pkg/logtail.ParseLine` 跑过样例（测试文件是临时的，已删除；输出见 §1.6、§4.3）。
- **没有**为 FSDP / ColossalAI / Paddle 编造正则：它们的源码/文档里没有 per-step 行，写了就是造假。

复现命令（在 `/tmp/fmt-src`，不放进仓库）：

```bash
curl -sSL -o ds-0.20.3.tar.gz https://codeload.github.com/microsoft/DeepSpeed/tar.gz/refs/tags/v0.20.3
curl -sSL -o mt-0.20.1.py  https://raw.githubusercontent.com/NVIDIA/Megatron-LM/core_v0.20.1/megatron/training/training.py
# 行号按 tag 固定，grep -n '_report_progress\|consumed samples' 即可复核
```

---

## 6. 如果要支持它，最小改动是什么

### 6.1 最值得适配：DeepSpeed

**理由**（按重要性）：

1. **格式最稳**：`_report_progress` 的字符串从 v0.9.5 到 v0.20.3 逐字没变，四个 tag 全部核对过；这比 Megatron 的版本漂移还稳。
2. **它带 `skipped`**：这是 Odin 现有信号里没有的“优化器因 overflow 跳过更新”的计数，正好是训练稳定性检测想要的量（比只看 loss 更早）。
3. **实现最小**：两种行、两个正则、一个 parser，不需要读 config、不需要跨行状态。
4. **覆盖面**：DeepSpeed 是 verl/Megatron 之外最常见的训练栈；FSDP 没有格式、ColossalAI/Paddle 没有格式，能适配的只剩它和 MindSpore，而 MindSpore 的 step 还是 epoch 内的。

**代价（必须写进文档/告警）**：≥0.16.0 默认 `steps_per_print: None`，且 INFO 默认被 WARNING 吞。用户不显式打开，parser 永远看不到行——这不是 parser 的 bug，是上游默认值。

**最小改动**：

1. `pkg/logtail/parse.go` 增加：

```go
// DeepSpeed recognises the progress report DeepSpeedEngine prints every
// steps_per_print optimizer steps (engine.py: L4069-L4072 @ v0.20.3):
//
//	[2024-11-12 14:27:51,794] [INFO] [logging.py:129:log_dist] [Rank 0] step=10, skipped=0, lr=[0.0001], mom=[[0.9, 0.98]]
//
// step is global_steps+1 at the call site, so step=0 is the initialisation
// report and is rejected. The line has no total, no tokens, no loss and no
// grad_norm; see docs/FRAMEWORK_FORMATS.md.
type DeepSpeed struct{}

var reDeepSpeedStep = regexp.MustCompile(`\bstep=(\d+), skipped=(\d+), lr=(.+?), mom=(.+)$`)

func (DeepSpeed) Name() string { return "deepspeed" }

func (DeepSpeed) Parse(line string) (StepLine, bool) {
	m := reDeepSpeedStep.FindStringSubmatch(line)
	if m == nil {
		return StepLine{}, false
	}
	step, err := strconv.Atoi(m[1])
	if err != nil || step == 0 { // 初始化行，不是训练步
		return StepLine{}, false
	}
	return StepLine{Step: step, Rest: line[strings.Index(line, "step="):]}, true
}
```

2. 在 `ParseLine` 里排在 `Generic` **之前**（`step=10` 会被 Generic 的 `(step|iter|iteration)\s*[:=]?\s*(\d+)` 命中，先被吃掉就丢了 `skipped`）。
3. PipelineEngine 若也要支持，再加一个 `reDeepSpeedPipe`，在同一个 `Parse` 里先试 engine 行、再试 pipe 行；pipe 行可以额外产出 `train.loss`。
4. fixture 来源：
   - 真实 engine 行：上面 HF 的 `logs/train.17.log`（已核对 URL 可访问），或本地跑一个最小作业抓：`deepspeed --num_gpus=1 train.py`，config 里 `"steps_per_print": 1`，并确认 `--log_level info`。
   - pipe 行：`deepspeed --num_gpus=2 train.py --pipe_parallel_size 2`，config 同样 `"steps_per_print": 1`；这行是 `print()`，不需要 INFO 级别。
   - 把抓到的原行直接放进 `pkg/logtail/parse_train_test.go`，断言 `Step`、`skipped`、`lr`（列表取第一个数）。
5. 不建议在这一步做 loss/grad_norm：engine 行没有；pipe 行有 loss 但覆盖的是 pipeline 用法，等有真实日志再单独加。

### 6.2 FSDP / PyTorch

**不加 parser。** 没有可锚定的框架行，加了就是猜。最多在文档里给用户一个推荐格式（`step=N loss=X`），让现有 `Generic` 去接；但 `Generic` 现在不解析 loss，收益有限。

### 6.3 MindSpore

如果要支持，最小改动是：

```go
// LossMonitor.step_end: print("epoch: %s step: %s, loss is %s" % (...))
type MindSpore struct{}
var reMindSporeStep = regexp.MustCompile(`^epoch: (\d+) step: (\d+), loss is (.+)$`)
```

`StepLine.Step` 只能填 epoch 内 step（源码里就是这个值），`Total`/`Tokens` 为 0；`loss` 用 `parseTrainFloat` 解析，失败就不产出 metric。fixture 来源：跑 `model.train(1, dataset, callbacks=LossMonitor())` 抓 stdout，或按 [`_loss_monitor.py#L92`](https://github.com/mindspore-ai/mindspore/blob/v2.11.0/mindspore/python/mindspore/train/callback/_loss_monitor.py#L92) 的格式串构造（构造的必须标注“未在集群验证”）。注意多卡会重复打印，消费端按 `(epoch, step)` 去重。

### 6.4 ColossalAI / Paddle

**不加 parser。** ColossalAI 现代 API 没有训练循环；Paddle 核心没有 per-step 行，PaddleNLP 的行是上层库实现细节。写了也无法在生产里稳定命中。

---

## 7. 附：本次核对的文件与版本

| 框架 | tag | 文件 | 用途 |
|---|---|---|---|
| DeepSpeed | v0.9.5 / v0.14.5 / v0.18.2 / v0.20.3 | `deepspeed/runtime/engine.py` | `_report_progress` 字符串与行号 |
| DeepSpeed | v0.14.5 / v0.15.0 / v0.16.0 / v0.18.2 / v0.20.3 | `deepspeed/runtime/constants.py` | `steps_per_print` 默认值 |
| DeepSpeed | v0.14.5 / v0.16.0 / v0.18.2 / v0.20.3 | `deepspeed/utils/logging.py` | formatter 与默认 logger 级别 |
| DeepSpeed | v0.20.3 | `deepspeed/runtime/pipe/engine.py` | PipelineEngine 的 `steps: ... loss: ...` 行 |
| DeepSpeed | v0.20.3 | `docs/_pages/config-json.md` | 文档与源码的默认值冲突 |
| Megatron-LM | v2.6 / core_v0.12.0 / core_v0.15.3 / core_v0.20.1 | `megatron/training.py` / `megatron/training/training.py` | iteration 行与版本差异 |
| Megatron-LM | core_v0.20.1 | `megatron/training/utils/common_utils.py` | `print_rank_last` |
| Megatron-LM | core_v0.20.1 | `pretrain_gpt.py` | `lm loss` 键的来源 |
| PyTorch | v2.9.0 | `torch/distributed/fsdp/fully_sharded_data_parallel.py` | FSDP 是 wrapper，无 trainer |
| ColossalAI | v0.5.1 | `colossalai/booster/booster.py`、`colossalai/legacy/trainer/hooks/_log_hook.py` | Booster 无循环；legacy 只有 epoch 行 |
| MindSpore | v2.11.0 | `mindspore/python/mindspore/train/callback/_loss_monitor.py`、`_callback.py` | `LossMonitor` 格式与 loss 取值 |
| PaddleNLP | v3.0.0-beta4 / v2.8.1 | `paddlenlp/trainer/trainer_callback.py`、`trainer.py` | callback 日志行 |

> 本集群宿主机 `python3` 里没有 torch/deepspeed/colossalai/mindspore/paddle（逐个 `import` 均失败），节点上也没有 `kubectl` 可进容器取证；因此除 verl/Megatron 外，本文所有格式都是**读源码 + 官方文档**得到，**未在本集群验证**。

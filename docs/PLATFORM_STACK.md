# 平台技术栈：从作业现场反推的组装关系

只读追查。本文只写能在机器上指到的东西：`文件:行`、日志原文、命令输出。**没有证据的一律进第 4 节**，不写成结论。

三个仓库的自述（`frozen-source/*/pyproject.toml`）几乎不说明组装关系。真正的组装在启动脚本、`/proc/<pid>/environ` 和 Ray 的进程标题里。

---

## 0. 观测对象

两个**当时都在跑**的作业，栈形态不同：

| 作业 | 运行目录 | 形态 |
|---|---|---|
| `hzwen` / `train-30b-sglang` | `RUN` = `/xj-home/agentinfra/hzwen/train_outputs/30b_cc_megatron_sglang_colocate_async/outputs/2026-12-10/10-20-35` | 4 节点 colocate async（训练卡同时跑推理） |
| `fxpan` / `ky2501_mg_sg_agentcube` | `FX` = `/xj-home/agentinfra/fxpan/workshop/agent_RL/runs/ky2501_mg_sg_agentcube_20261211_094826_r3NPjF` | 2 训练 + 2 推理，非 colocate |

`RUN` 是主证据：`ky.log` 53 MB，2026-12-10 17:19 起写，2026-12-11 11:53 仍在增长；`effective-config.yaml` 44 KB / 1271 行。**本文所有结论只保证对 `hzwen` 这个作业成立**（`fxpan` 只取了入口层，见 §4.8）。

**第一个必须先纠正的前提：这个作业不在题目给的节点列表上。** 日志里出现过的节点 IP 只有 4 个：

```
$ grep -oE "ip=10\.118\.[0-9]+\.[0-9]+" RUN/ky.log | sort | uniq -c | sort -rn
  21354 ip=10.118.60.87
  18546 ip=10.118.60.89
  18115 ip=10.118.60.94
   2458 ip=10.118.60.91
```

`.87` 是 Ray head 且同时是 4 个训练节点之一。`10.118.60.88 / 90 / 105` 上跑的是 `fxpan` 那个作业（现场 `ps` 已确认）。见 §5.5。

---

## 1. 组件表

`frozen-source/` 顶层只有三个目录；另外两个会出现在进程里的东西根本不在冻结源码里：

```
$ ls RUN/frozen-source/
tokenflow  uni-agent  verl
```

| 组件 | 日志前缀 | 真实进程标题（`/proc/<pid>/cmdline`） | 职责 | 证据 |
|---|---|---|---|---|
| **verl**（fork） | `Runner`、`WorkerDict` | `ray::TaskRunnerV1`、`ray::WorkerDict` | PPO 驱动 + Megatron 训练/推理 worker 的外壳 | `RUN/frozen-source/verl/pyproject.toml:15`（`name = "verl"`）；`verl/verl/trainer/main_ppo.py:111-112`；`verl/verl/single_controller/ray/base.py:1008`（`class WorkerDict(worker_cls)`） |
| **aster** | 无（前缀统计里没有它；启动期记录写在 `patches/verl/*.log`） | 无独立进程 | verl 仓库里的**第二个包**：启动期给 verl/hydra/transformers/sglang 打补丁，用 feature flag 选行为 | `RUN/frozen-source/verl/aster/`（`config/{features,megatron,aligned,spark_x3}.json`、`src/aster/` 1004 个 .py）；`RUN/patches/verl/run.aster-bootstrap-patches.*.log` 首字段 `phase=config`；分发名 `aster-0.1.0` |
| **sglang 0.5.23** | `SGLangHttpServer` | `ray::SGLangHttpServer` → 子进程 `sglang::scheduler`、`sglang::detokenizer` | 推理引擎：HTTP 前端 actor + 每卡一个 scheduler 子进程 | `verl/verl/workers/rollout/sglang_rollout/async_sglang_server.py:189 / :348 / :521`；`sglang/srt/managers/scheduler.py:6294`（`setproctitle(f"sglang::scheduler{prefix}")`）；`sglang-0.5.23.dist-info` |
| **tokenflow** | 无独立日志（借 `SGLangHttpServer` 前缀，全局 2 条） | 无独立进程 | **sglang 插件**：注册 Spark 模型、attention backend、工具/推理解析器、hook | `RUN/frozen-source/tokenflow/pyproject.toml:8`（"Collection of out-of-tree SGLang Spark plugins"）、`:22-23`（`[project.entry-points."sglang.srt.plugins"]` / `tokenflow = "tokenflow.register:register"`）；详见 §2-⑫ |
| **transfer_queue 0.1.10** | `TransferQueueController`（`SimpleStorageUnit` 从不打日志） | `ray::TransferQueueController`、`ray::SimpleStorageUnit` | 训练与 rollout 之间的**样本 KV 存储**（CPU 侧），不是模型权重通道 | `site-packages/transfer_queue/controller.py:941`、`storage/simple_storage.py:140`；`transferqueue-0.1.10.dist-info`；`RUN/effective-config.yaml:1062-1072` |
| **uni-agent** | `AgentFrameworkWorker`、`_GatewayActor` | `ray::AgentFrameworkWorker`、`ray::_GatewayActor` | agent 框架：会话/轨迹/工具，以及给 agent 用的 HTTP 网关 | `uni_agent/framework/entry.py:121-143`；`uni_agent/gateway/gateway.py:53` |
| **agent runner** | `_run_agent_runner_ray_task` | `ray::_run_agent_runner_ray_task`（**task，不是 actor**） | 每个样本一个 Ray task，在 ifly sandbox 里跑 `claude_code` | `uni_agent/framework/framework.py:118-119`；`effective-config.yaml:528-530`；运行证据见 §2-⑧ |
| **reward loop** | `RewardLoopWorker` | `ray::RewardLoopWorker` | reward 计算 worker | `verl/verl/experimental/reward_loop/reward_loop.py:93` |
| **Ray** | 前缀的制造者 | — | 提供 actor/task 名、日志去重聚合、PID 命名空间 | `ray/_private/worker.py:2288-2308`；`ray/_private/ray_logging/__init__.py:234` |

**日志前缀的量**（`grep -oE "\((Name) pid="` 统计，含 `, ip=` 变体）：

```
 270347 AgentFrameworkWorker
  47545 _GatewayActor
  15998 _run_agent_runner_ray_task
   2112 Runner
   1042 WorkerDict
    611 SGLangHttpServer
     28 get_master_addr_port
      3 TransferQueueController
      2 RewardLoopWorker
      1 MonitorHubActor
```

---

## 2. 调用链

从提交到训练共 10 层。每层给"谁调谁"和证据。

**① 提交：`ky_cli` 把一个 RayJob 丢给集群**

`RUN/ky_submit_ifly_colocate_async.sh:69-93` 组装 `ky exp submit RayJob ... -l ${LOG_FILE}`。所以 `ky.log` **不是训练进程的日志文件**，而是 Ray Job 的日志流——文件头就是 Ray CLI 的原文：

```
2026-12-10 17:19:06,394 INFO cli.py:42 -- Job submission server address: http://10.118.60.91:8265
2026-12-10 17:19:06,592 SUCC cli.py:67 -- Job 'bt-hzwen-07a48944-5ae1' submitted successfully
2026-12-10 17:19:06,594 INFO cli.py:351 -- Tailing logs until the job exits (disable with --no-wait):
```

**② 冻结源码：提交前把三个仓库拷成快照**

`RUN/ky_submit_...sh:38` 调 `python -m tools.ifly_job_runtime.prepare_megatron_sglang snapshot`；实现在 `uni-agent/tools/ifly_job_runtime/prepare_megatron_sglang.py:36-75`：对三个 root 各跑 `git rev-parse HEAD` + `git ls-files` + `shutil.copy2`，把 commit 和每个文件的 sha256 写进 `source-provenance.json`。

| 目录 | commit | 文件数 |
|---|---|---|
| `verl` | `5031b3c0ff862520546d162e779e7cefe24c96d3` | 1862 |
| `uni-agent` | `39134da9d73fb83c63106d071fb0aa48f7b3669b` | 211 |
| `tokenflow` | `64b807b43256da98790f3acdfcdc15029a9d7b3f` | 144 |

> 这是**快照**，不是安装源。真正被 `import` 的是谁，见 §2-③ 与 §4.6。

**③ 环境：三个仓库进 `PYTHONPATH`，aster 从 verl 里长出来**

`RUN/env_spark.sh:5-16` 是全场唯一的"组装声明"：

```bash
export UNI_AGENT_ROOT="${RUN_OUTPUT_DIR}/frozen-source/uni-agent"
export VERL_ROOT="${RUN_OUTPUT_DIR}/frozen-source/verl"
export TOKENFLOW_ROOT="${RUN_OUTPUT_DIR}/frozen-source/tokenflow"
export PYTHONPATH="${UNI_AGENT_ROOT}:${VERL_ROOT}:${VERL_ROOT}/aster/src:${TOKENFLOW_ROOT}"
export ASTER_CONFIG_PATH="${VERL_ROOT}/aster/config/megatron.json"
```

真实进程里能一字不差读到（`/proc/59800/environ`）：

```
PYTHONPATH=.../frozen-source/uni-agent:.../frozen-source/verl:.../frozen-source/verl/aster/src
```

注意：训练 worker 只有 **3 段，没有 tokenflow**；`sglang::scheduler`（`/proc/68417/environ`）有 **4 段**，末尾正是 `.../frozen-source/tokenflow`。tokenflow 只对推理侧可见——这不是巧合。

**④ driver：`run_megatron_sglang` 是真正的入口**

`RUN/multi_node_train_spark_30b_cc_ifly_colocate_async.sh:87`：

```bash
exec "${SPARK_ENV_PREFIX}/bin/python" -m tools.ifly_job_runtime.run_megatron_sglang \
    "${output_dir}" model_engine=megatron trainer.use_v1=True ...
```

现场进程（`.91`）与之对应：`python -m tools.ifly_job_runtime.run_megatron_sglang /xj-home/.../2026-12-10/10-20-35 model_engine=megatron ...`，父进程是 `ray::JobSupervisor`。

这个 driver 干三件事：

- `:12-28` 用 hydra `compose(config_name="ppo_trainer")` 从 `${VERL_ROOT}/verl/trainer/config` 读配置，把 `runtime_env.yaml` 拼进 `ray_kwargs.ray_init.runtime_env`；
- `:113` `OmegaConf.save(config, job / "effective-config.yaml")` —— **这就是 `effective-config.yaml` 的出处**：driver 落盘，不是框架自写；
- `:91-92` `ray.init(address=os.environ["RAY_ADDRESS"], runtime_env=runtime)` → `run_ppo(config, task_runner_class=runner)`。

**⑤ `Runner`：为什么所有训练指标都挂在这个前缀下**

`run_megatron_sglang.py:39-40`：

```python
@ray.remote(num_cpus=1)
class Runner(TaskRunnerV1.__ray_metadata__.modified_class):
```

它**动态继承** verl 的 `TaskRunnerV1`，只换了名字和资源。于是：

- 日志前缀 `Runner` = Ray 的 `actor_name`（= 动态子类名）；
- 但进程标题是 `ray::TaskRunnerV1.run`——**继承来的基类名**，不是 `Runner`（实测映射见 §5.2）；
- 那一大坨 `{'actor_rollout_ref': ...}` 来自 `verl/.../main_ppo.py:153` 的 `pprint(OmegaConf.to_container(config, resolve=True))`，不是报错；
- 每个 step 的指标也由它打：`(Runner pid=1470, ip=10.118.60.87) step:1 - ... - training/update_step:1 - training/sync_step:1 - training/param_version:1`。

**⑥ 训练主循环：`TaskRunnerV1.run` 的语句顺序就是执行顺序**

`verl/verl/trainer/main_ppo.py:142-172`：

```python
import transfer_queue as tq
trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)   # :150 → colocate_async
config.transfer_queue.enable = True                             # :152
pprint(OmegaConf.to_container(config, resolve=True))            # :153 ← 日志里那坨 dict
tq.init(config.transfer_queue)                                  # :158
self.trainer = trainer_cls(config=config); self.trainer.init()   # :161-162
self.init_agent_loop_manager()                                  # :163
self.trainer.fit(self.agent_loop_manager)                       # :164
```

`init_agent_loop_manager`（`:120-140`）用配置里的 `agent_loop_manager_class`，本作业为 `ManagedAgentFrameworkRolloutAdapter`（`effective-config.yaml:422`）——一个只覆写 `close()` 做 rollout 取消的 25 行子类（`ifly_job_adapter.py:8-23`）。

**⑦ agent 层：`AgentFrameworkWorker` 是唯一同时摸到两边的东西**

`uni_agent/framework/entry.py:121-143`：

```python
@ray.remote
class AgentFrameworkWorker:
    def __init__(self, *, config, gateway_manager, ...):
        tq.init()                                      # :130 ← agent 进程里又 init 一次 TQ
        self.framework = build_agent_framework(...)     # :132
    async def generate_sequences(self, prompts):        # :138
        await self.framework.generate_sequences(prompts)
```

它同时持有 verl 的 `transfer_queue` 客户端（`:130`）和 uni-agent 的 `AgentFramework`（`:132`）。样本"写回"走这条路。

**⑧ agent 执行：一个 Ray task 里跑 `claude_code`**

`uni_agent/framework/framework.py:118-135` 的 `_run_agent_runner_ray_task` 物化 `runner_fqn` 后 `asyncio.run(runner(...))`。配置（`effective-config.yaml:526-530`）：

```yaml
agent_runners:
  claude:
    runner_fqn: uni_agent.framework.task_runner.run_task
    dispatch_mode: ray_task
    max_concurrent_sessions: 256
```

日志原文（沙箱内 claude 的 stdout 被回传）：

```
(_run_agent_runner_ray_task pid=11385) 2026-12-10 17:29:27 | …nts.claude_code.agent | WARNING  | claude_code: claude exited 1
(_run_agent_runner_ray_task pid=11385) --- stdout (tail) ---
(_run_agent_runner_ray_task pid=11385) API Error: 400 Invalid HTTP request received.
```

`.91` 上现场有 **65 个** `ray::_run_agent_runner_ray_task` 同时存在（并发 agent 会话）。那句 `API Error: 400` 是下一层回的。

**⑨ 网关：agent 只认 HTTP，`_GatewayActor` 把它翻成采样请求**

`uni_agent/gateway/gateway.py:53` 起：一个 Ray actor 里跑 FastAPI（`:103`），实现 Anthropic/OpenAI 两套 wire 协议（`:18-28`），按 session 持 `GatewaySession`（`:99`）。启动即打端口：

```
(_GatewayActor pid=10790, ip=10.118.60.87) INFO:2026-12-10 17:26:23,433:HTTP server started on port 39163
(_GatewayActor pid=10209, ip=10.118.60.94) INFO:2026-12-10 17:26:17,738:HTTP server started on port 45119 [repeated 7x across cluster]
```

`repeated 7x` + 1 = 8 个网关 actor，与 `gateway_count=8` 一致。**端口是随机分配的**，没有固定值。

**⑩ 推理：sglang 两个进程 + 一个 detokenizer**

`SGLangHttpServer.launch_server`（`async_sglang_server.py:348`）调 sglang 自己的 `Engine._launch_subprocesses`（`:521/:533/:542`），产出 `sglang::scheduler` 子进程；进程名由 `sglang/srt/managers/scheduler.py:6294` 的 `setproctitle` 设定。日志原文：

```
(SGLangHttpServer pid=5048, ip=10.118.60.87) SGLang http server: rollout_mode=<RolloutMode.HYBRID: 'hybrid'>, replica_rank=0, node_rank=0, nnodes=1, cuda_visible_devices='0', role=null
```

`HYBRID` = 训练/推理同卡，与 `NNODES_ROLLOUT=0`（`RUN/env.sh:6`）、`rollout.nnodes: 0`（`effective-config.yaml:339`）、`hybrid_engine=True`（driver 命令行）一致。

**⑪ 权重同步：`naive` checkpoint engine，靠 `param_version` 看进度**

`effective-config.yaml:423-426`：

```yaml
checkpoint_engine:
  _target_: verl.workers.config.CheckpointEngineConfig
  backend: naive
  update_weights_bucket_megabytes: 2048
```

接口在 `verl/verl/workers/rollout/base.py:54`（`async def update_weights(weights: Generator[tuple[str, Tensor], ...], wire_format=...)`），sglang 侧实现在 `.../sglang_rollout/sglang_rollout.py:334`。每 step 的 `training/update_step / sync_step / param_version` 就是同步进度的可观测面。

**⑫ tokenflow：没有进程，是 sglang 进程里的插件**

题目问"它在 `PYTHONPATH` 里、在进程里有痕迹，但从没见它单独打日志"。四问四答：

**(a) 里面有什么** —— 一个 sglang 的**模型 + 算子 + 服务端 hook** 集合，不是数据通道：

```
tokenflow/
  register.py          # 唯一入口：ModelRegistry.register("tokenflow.entries", overwrite=True)
  entries/             # sparkv1 / sparkv1_dspark / sparkv2 / sparkx3 四套模型入口
  models/spark{v1,v2,x3}/   # 模型实现：layers/ ops/ backends/ serving/（含 tool_parser、prefill/decode 后处理）
  hooks/               # deepep、mooncake_key、kvcache_profile、model_loader、http_output_lifecycle、
                       # mtp_dp_compat、pd_request_guard、parallel_sample_fix、process_bootstrap、register
  loaders/crypt_sf/    # 加密 safetensors 头解析
  licensing/           # 授权（见下）
  observability/       # OTLP 日志、请求耗时
```

`register()` 干的事（`tokenflow/register.py`）：注册 X3 配置与 backend、`ModelRegistry.register("tokenflow.entries", overwrite=True)`、注册 hpcxf runner、SparkV1 的 config parser / transformers / reasoning parser / tool parser，最后 `hooks.register_hooks()`。

**(b) 谁 import 它** —— 三方对比（`grep -rn "import tokenflow\|from tokenflow"`）：

| 位置 | 命中 |
|---|---|
| `frozen-source/verl/verl`（verl 本体） | **0** |
| `frozen-source/uni-agent` | **0** |
| `frozen-source/verl/aster` | **59** |

也就是说 **verl 和 uni-agent 完全不认识 tokenflow，认识它的是 aster**。而真正的加载**不是 import，是 sglang 的插件机制**：

- 包声明了 entry point：`tokenflow/pyproject.toml:22-23` 的 `[project.entry-points."sglang.srt.plugins"]`；
- sglang 侧按组发现：`sglang/srt/plugins/__init__.py:29`（`GENERAL_PLUGINS_GROUP = "sglang.srt.plugins"`）、`:51`（`SGLANG_PLUGINS` 白名单）；
- 进程环境变量开门：`/proc/68417/environ` 里 `SGLANG_PLUGINS=tokenflow,aster_runtime` —— 注意 `aster_runtime` 也在里面（`aster-0.1.0.dist-info/entry_points.txt` 的 `[sglang.srt.plugins] aster_runtime = aster.sglang.plugin:register`）。**同一个插件口子里，aster 和 tokenflow 是并列的两个插件。**

**(c) 有没有自己的进程/端口** —— 没有。

- `grep -rn setproctitle frozen-source/tokenflow` = **0**：它从不改进程名，所以进程表里永远只有 `sglang::scheduler` / `sglang::detokenizer`，没有 tokenflow。
- **它其实打了日志，只是借了 sglang 的前缀。** 这是"从没见它单独打日志"的真正原因——`grep -i tokenflow RUN/ky.log` 只有 8 行，其中 6 行是配置 dump，剩下 2 条真日志挂在 `SGLangHttpServer` 名下：

```
(SGLangHttpServer pid=5056, ip=10.118.60.87) [2026-12-10 17:23:01] [tokenflow] registered external model entries
(SGLangHttpServer pid=5056, ip=10.118.60.87) [2026-12-10 17:23:01] [tokenflow] registered unified plugin
(SGLangHttpServer pid=4783) [2026-12-10 17:23:05] [tokenflow] registered unified plugin [repeated 63x across cluster]
```

  对照 `tokenflow/register.py`：这两句就是它唯一的 `logger.warning`。**前缀是 sglang 的，不是它的**——所以按前缀找"tokenflow 进程"永远找不到，而按前缀统计会把它算进 `SGLangHttpServer`。
  `[repeated 63x]` + 1 = 全局 64 次发射；而 4 节点 × 8 卡只有 32 个 sglang server，**为什么是 2 倍未确认**（可能是 actor 与其 fork 出的 scheduler 各注册一次，未验证）。
- 另一个开关也在环境里：`TOKENFLOW_PURE_PYTHON='1'`（`(Runner pid=1470)` 的 runtime_env dump 里可见）。
- 授权模块确实起了一个服务，但是 **本机 Unix socket**，不是 TCP 端口：`tokenflow/licensing/service.py:1` 的注释就是 "One Vesta Net owner per service node; workers share a local Unix socket"，实现用 `multiprocessing.managers.BaseManager`（`:14`）+ `_CHANNEL = "_TOKENFLOW_LICENSE_SERVICE"`（`:17`）。
- 它活在谁里面：`/proc/68417`（`sglang::scheduler`）的 `PYTHONPATH` 第 4 段是 `.../frozen-source/tokenflow`，而 `ray::WorkerDict` 的 `PYTHONPATH` 只有 3 段。**只有推理进程加载它。**

**(d) 和 `SimpleStorageUnit`（transfer_queue）是什么关系** —— 没有关系。

- `grep -rn transfer_queue frozen-source/tokenflow` 的 6 处命中全是 sglang 自己的耗时字段名（`prefill_transfer_queue_entry_time`、`decode_transfer_queue_entry_time`，见 `hooks/kvcache_profile.py:679`、`observability/request_timing.py:26-48`），**与 verl 的 `transfer_queue` 包无关**，只是词面撞了。
- 两者分处两层：`transfer_queue` 是 verl 侧的**样本 KV**（`model_engine` 之外的数据面），tokenflow 是 sglang 侧的**模型/算子**。前者在训练与 agent 之间搬样本，后者决定推理引擎怎么算。

所以把 `tokenflow` 当成"传输层"是错的——**传输是 transfer_queue，tokenflow 是推理引擎的插件**。

---

## 3. 配置里的技术栈指纹

`RUN/effective-config.yaml`（1271 行）里能**单独判定归属**的键：

| 键 | 真实值 | 行 | 它判定什么 |
|---|---|---|---|
| `model_engine` | `megatron` | 1 | 梯度算在 Megatron 上，不是 FSDP/DeepSpeed |
| `actor._target_` | `verl.workers.config.McoreActorConfig` | 108 | actor 是 Mcore 实现 |
| `actor.optim._target_` | `verl.workers.config.McoreOptimizerConfig` | 5 | 优化器也走 Mcore |
| `actor.strategy` | `megatron` | 110 | 冗余确认 |
| `ref.strategy` | `megatron` | 219 | ref 也 Megatron |
| `critic.strategy` | `megatron` | 737 | critic 也 Megatron |
| `rollout.name` | `sglang` | 337 | 推理引擎是 sglang |
| `rollout.mode` | `async` | 338 | 异步 rollout |
| `rollout.nnodes` | `0` | 339 | 不额外占节点 = colocate |
| `trainer.use_v1` | `true` | 1112 | V1 trainer |
| `trainer.v1.trainer_mode` | `colocate_async` | 1114 | **最值钱的一条**：colocate + 异步 |
| `trainer.v1.colocate_async.parameter_sync_step` | `1` | 1118 | 每 step 同步一次权重 |
| `trainer.nnodes` / `n_gpus_per_node` | `4` / `8` | 1095-1096 | 32 卡 |
| `actor.megatron.{tensor,expert,pipeline,context}_model_parallel_size` | `1 / 8 / 1 / 4` | 48-53 | EP8 + CP4 |
| `rollout.{tensor,data,expert,pipeline}_model_parallel_size` | `1 / 1 / 1 / 1` | 356-359 | 推理单卡一份 |
| `actor.megatron.{param,grad,optimizer,communicator}_offload` | 全 `true` | 44-47 | 显存让给推理（§5.4） |
| `transfer_queue.enable` | `true` | 1063 | 样本走 TQ |
| `transfer_queue.backend.storage_backend` | `SimpleStorage` | 1068 | 不是 Mooncake |
| `...SimpleStorage.num_data_storage_units` | `8` | 1071 | 8 个存储 actor |
| `reward.custom_reward_function.path` | `pkg://uni_agent.framework.task_runner` | 908 | **uni-agent 挂进 verl 的入口** |
| `rollout.agent.agent_loop_manager_class` | `tools.ifly_job_runtime.ifly_job_adapter.ManagedAgentFrameworkRolloutAdapter` | 422 | agent loop 被 ifly 适配层接管 |
| `...agent_runners.claude.runner_fqn` | `uni_agent.framework.task_runner.run_task` | 528 | agent 执行体 |
| `...agent_runners.claude.dispatch_mode` | `ray_task` | 529 | 每样本一个 Ray task |
| `rollout.multi_turn.format` | `spark` | 410 | 模板族是 spark |
| `rollout.engine_kwargs.sglang.model_config_parser` | `spark_v1` | 382 | 模型解析器走 tokenflow 注册的那套 |
| `rollout.engine_kwargs.sglang.attention_backend` | `dsa` | 381 | DSA attention |
| `trainer.project_name` | `uni-agent-swe-claude-megatron-sglang` | 1086 | 名字本身把四件事写全了 |

一句话判据：**`model_engine: megatron` + `rollout.name: sglang` + `trainer.v1.trainer_mode: colocate_async` + `transfer_queue.backend.storage_backend: SimpleStorage`** 同现，即锁定本文这套栈。

`aster` 的指纹不在 yaml 里，在两处：

1. 环境变量 `ASTER_CONFIG_PATH=RUN/aster-recovery.json`（`env_spark.sh:10-13`），内容 = `megatron.json` + 4 个覆盖项（`prepare_megatron_sglang.py:22-33`）：
   `training.multi_trajectory_masked_sessions`、`training.empty_minibatch_guard`、`rollout.gateway_generation_metadata`、`rollout.remote_generation_cancellation` 全 `true`。
2. driver 命令行里的 `algorithm._target_=aster.verl.trainer.ppo.v1.utils.truncation_contract.SparkTruncationAlgoConfig` —— **算法的配置类本身来自 aster**。

---

## 4. 没搞清楚的

按"卡在哪"分类。这些**不要**当结论引用。

**4.1 题目里的两个前缀，在这个作业里不存在**

> `SimpleStorageUnit`、`ManagedTaskRunner`

- **`SimpleStorageUnit` 一行日志都没打过。** `grep -c SimpleStorageUnit RUN/ky.log` = `0`；`grep -rn "class SimpleStorageUnit" frozen-source/` = 空（它不在冻结源码里）。但**进程在**：`.91` 上 `ray::SimpleStorageUnit` 两个（host pid 58985/58989，各 71 线程），类在 `site-packages/transfer_queue/storage/simple_storage.py:140`。所以"日志前缀表里没有" ≠ "没在跑"。
- **`ManagedTaskRunner` 是另一条 recipe 的类**：`uni-agent/tools/ifly_job_runtime/run_driver.py:51`；本作业走 `run_megatron_sglang`（`class Runner`，`:40`）。本作业日志里 0 次。两者手法相同（动态继承 `TaskRunnerV1` 再改名），所以**看到 `Runner`/`ManagedTaskRunner` 不能反推是同一个作业**。

**4.2 `MonitorHubActor`：1 行日志，找不到类**

`RUN/ky.log` 里出现 1 次，进程侧 `.87` 有 1 个 `ray::MonitorHub`（comm 截断）。但 `grep -rn "class MonitorHubActor"` 在 `frozen-source/` 三仓库、`site-packages/{transfer_queue,sglang}` 全为空。可能来自 Ray dashboard 侧或某个未冻结的包。**未确认，不要引用。**

**4.3 权重同步只到接口层，没看到 wire**

能确认：`backend: naive`、`update_weights_bucket_megabytes: 2048`、接口签名（`base.py:54`）、sglang 侧位置（`sglang_rollout.py:334`）、`param_version` 每 step 递增。
**没确认**：`naive` 是 NCCL broadcast 还是 CUDA IPC/host 内存；2 GB 桶怎么切。日志里没有搬运过程的任何一行（`grep -i update_weights` 只命中配置 dump 里的键名）。要确认得读 `sglang_rollout.py:334` 往下约 200 行——本次没做。

**4.4 采样时刻的显存，不能当训练峰值**

`.91` 上按 GPU UUID 配对是硬的（8 卡 8 对，每卡各一个）：

| 进程 | 显存 |
|---|---|
| `ray::WorkerDict` | 4564–4804 MiB |
| `sglang::scheduler` | 125824–135312 MiB |

训练侧只占 4.6 GB，方向与四项 offload 全开一致（`effective-config.yaml:44-47`）。但**这是 rollout 阶段的采样**，没观测到训练阶段峰值；"4.6 GB 是常态"这句话没有证据。

**4.5 `SPARK_ENV_CONFIG` 指向的文件已经不存在**

`RUN/env.sh:2` 指向 `/xj-home/.../environments/spark_megatron_sglang/env.sh`，现场 `ls` 报 `No such file or directory`（Workspaces 已改版）。它原本设什么——尤其 `SPARK_ENV_PREFIX`、`SGLANG_PLUGINS`、`SGLANG_*_CACHE_DIR` 是谁设的——无法从该文件确认。**这些变量在 `/proc/<pid>/environ` 里能看到结果，看不到设置者。**

**4.6 `frozen-source` 是快照，不是导入源**

用生产 `PYTHONPATH` + 生产 venv 跑 `import` 探针：

```
tokenflow:      .../frozen-source/tokenflow/tokenflow/__init__.py
aster:          .../frozen-source/verl/aster/src/aster/__init__.py
uni_agent:      .../frozen-source/uni-agent/uni_agent/__init__.py
transfer_queue: .../site-packages/transfer_queue/__init__.py
sglang:         .../site-packages/sglang/__init__.py
```

即**三个冻结仓库确实赢过 venv 里的 editable 安装**（venv 另有 `__editable__.tokenflow-0.0.0.pth` → `Workspaces/agentic_rl_sglang/tokenflow`、`__editable__.aster-0.1.0.pth` → `Workspaces/agentic_rl_sglang/verl/aster/src`）。但这是**同环境复现**，不是从活进程里读出来的（Python 不保留已加载模块的路径）。活进程侧只有间接证据：`PYTHONPATH` 里确实有这四段。

**4.7 节点归属与预期不符，原因不明**

工单给的 `.88/.90/.91/.94/.105` 与实际不符（§0）。为什么调度到 `.87/.89/.91/.94`、`fxpan` 为什么落在另外三台——只记录了事实，没查调度器。

**4.8 `fxpan` 只取了入口层**

`FX/env.sh:17-20` 是另一套组装（`REPO_ROOT/aster/src` + `REPO_ROOT` + `uni_agent` + `vendor`，**没有 frozen-source**）；`FX/entry.sh:30` 是 `TRAIN_NNODES=2` / `ROLLOUT_NNODES=2`；日志角色是 `FullyAsyncTrainer / FullyAsyncRollouter / FullyAsyncTaskRunner`（完全另一组前缀）。**没深挖**它的 `trainer_mode`、权重同步路径、是否也用 tokenflow。

---

## 5. 对 Odin 的影响

这一节是"之前的假设为什么失效"。每条都能在新证据上验。

### 5.1 日志里的 pid 不是主机 pid —— 这是最要命的一条

Ray 跑在 k8s pod 里，**有自己的 PID namespace**：

```
/proc/59800/ns/pid = pid:[4026549208]      # ray::WorkerDict（主机看得见的 pid）
/proc/1/ns/pid     = pid:[4026531836]      # 宿主 init
```

日志前缀里那个 `pid=2518`（`WorkerDict`）在主机上 `ls /proc/2518` → `No such file or directory`。**`(ip, pid)` 直接拿去查主机 `/proc` 会全部落空**，而且不报错——只是什么都找不到。

桥在 `NSpid`。实测（`.91`，主机 pid → 容器 pid）：

```
59800 | 59800 2171 | ray::WorkerDict.actor_rollout_compute_log_prob
58985 | 58985 1887 | ray::SimpleStorageUnit
65722 | 65722 4781 | ray::SGLangHttpServer
54585 | 54585 2004 | ray::JobSupervisor
```

反向也对得上：日志里 `(Runner pid=1470)` → 主机上 `NSpid` 第二列等于 1470 的进程是 host pid 1832070。

结论：**`/proc/<hostpid>/status` 的 `NSpid` 第二列才是日志 pid**。Odin 现在的 `rankinfo`/`gpuowner` 如果拿日志 pid 当身份，或者拿主机 pid 去和日志对，都会静默错。

### 5.2 前缀名 ≠ 进程名，而且名字会随方法变化

**同名不同物**：日志前缀 `Runner` 对应的主机进程标题是 `ray::TaskRunnerV1.run`——因为 `Runner` 继承的是 `TaskRunnerV1.__ray_metadata__.modified_class`，Ray 的进程标题用的是继承来的基类名。

```
host_pid=1832070 ns_pid=1470
  comm=[ray::TaskRunner]
  cmdline=[ray::TaskRunnerV1.run]
```

**同名会漂移**：actor 执行 remote 方法时，标题追加方法名：

```
pid=59800 comm=[ray::WorkerDict]         cmdline=[ray::WorkerDict.actor_rollout_compute_log_prob]
pid=65723 comm=[ray::SGLangHttp]         cmdline=[ray::SGLangHttpServer.generate]
pid=1834353 comm=[ray::WorkerDict]       cmdline=[ray::WorkerDict.actor_rollout_compute_log_prob]
```

**`comm` 还硬截断 15 字符**（实测 len=16 含换行）：

| 真实标题 | `comm` 只剩 |
|---|---|
| `sglang::scheduler` | `sglang::schedul` |
| `ray::SGLangHttpServer` | `ray::SGLangHttp` |
| `ray::SimpleStorageUnit` | `ray::SimpleStor` |
| `ray::TaskRunnerV1` | `ray::TaskRunner` |
| `ray::TransferQueueController` | `ray::TransferQu` |

结论：匹配**必须**读 `/proc/<pid>/cmdline`（setproctitle 写完整串）、用**前缀**匹配，并容忍 `.<method>` 后缀；`comm` 只能当粗筛。

### 5.3 一个 GPU 两个进程，两个都不是"训练进程"

`.91` 上 8 张卡，每张卡一对：`ray::WorkerDict`（~4.6 GB）+ `sglang::scheduler`（~130 GB），按 GPU UUID 一一对应。

后果：任何"一个 rank 一个 pid 一张卡"的模型都会**双计**——按卡统计会看到 16 个 compute app 在 8 张卡上；按 pid 归属显存/流量会把推理进程算成训练进程。`odin-gpuowner` 的 "card → pid" 必须允许 1:N。

### 5.4 一个"rank"是一棵树，不是一个进程

`.91` 上的进程标题直方图（同一时刻）：

```
 65  ray::_run_agent_runner_ray_task
 37  ray::IDLE
272  torch/_inductor/compile_worker/__main__.py --workers=32 ... --parent=<每个 WorkerDict 一个>
  8  sglang::scheduler
  8  sglang::detokenizer
  8  ray::WorkerDict.actor_rollout_compute_log_prob
  8  ray::SGLangHttpServer.generate
  2  ray::SimpleStorageUnit
  2  ray::_GatewayActor
  1  ray::AgentFrameworkWorker.generate_sequences
```

即每个训练 rank = `WorkerDict` + 一池 inductor 编译子进程（272 / 8 ≈ 34 个/rank）；每个推理副本 = `SGLangHttpServer` + `scheduler` + `detokenizer`。**"32 卡 = 32 个训练进程"这个假设在这里差了一个数量级**，按进程数做容量/异常判断会失真。

### 5.5 节点名单要看作业自己的日志，不要看工单

`.87/.89/.91/.94` vs 工单上的 `.88/.90/.91/.94/.105`。按外部清单拉 agent 会漏一半、又会去空节点上找作业。**作业的节点集合应当从日志里的 `ip=` 反查**（或者 Ray 侧），这条现成可得。

### 5.6 显存"消失"是设计，不是故障

四项 offload 全开（`effective-config.yaml:44-47`）+ sglang 的 `sleep/wake_up`（`async_sglang_server.py:459-462, 590-619`）意味着 rollout 阶段训练侧把参数/优化器放 CPU，权重同步时再回来。观察到 `ray::WorkerDict` 只有 4.6 GB 是**预期状态**，不能判成"训练进程没加载模型"。

同理 `sglang::scheduler` 占 130 GB 不是泄漏——`gpu_memory_utilization: 0.8`（`effective-config.yaml:350`）+ H200 141 GB。按"单进程显存越界"报警会天天误报。

### 5.7 训练"卡住"可能是 agent 在等沙箱

`step:1` 的指标里有：`training/sample_dispatch/batch_ready_s:4320.212229296565`（一个 batch 从下发到齐用 72 分钟）、`failed_slots:370`、`evicted_samples:12`。rollout 瓶颈在 agent 执行（每样本一个 Ray task 跑 `claude_code` + ifly 沙箱），不在 GPU。

后果：**GPU 利用率低 ≠ 训练有问题**。"算力作业不干活"类判据在这里会误判，得把 agent 侧 in-flight 会话数（当前 65 个 task）一起看。

---

## 附：证据复现

```bash
RUN=/xj-home/agentinfra/hzwen/train_outputs/30b_cc_megatron_sglang_colocate_async/outputs/2026-12-10/10-20-35
FX=/xj-home/agentinfra/fxpan/workshop/agent_RL/runs/ky2501_mg_sg_agentcube_20261211_094826_r3NPjF

# 1. 谁在跑、占哪张卡
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
ps -u hzwen -o pid,ppid,cmd | grep -E 'run_megatron_sglang|sglang|ray::'

# 2. 真实环境（不经 shell 二手转述）
tr '\0' '\n' < /proc/<pid>/environ | grep -E 'PYTHONPATH|SGLANG_PLUGINS|ASTER_'

# 3. 完整进程标题（comm 会截断，且带方法名）
tr '\0' ' ' < /proc/<pid>/cmdline

# 4. 日志 pid ↔ 主机 pid 的桥
grep '^NSpid' /proc/<hostpid>/status      # 第二列就是日志里那个 pid

# 5. 日志里的角色前缀
grep -oE '\([A-Za-z_0-9]+ pid=[0-9]+' $RUN/ky.log | sed -E 's/ pid=.*//; s/^\(//' | sort | uniq -c | sort -rn

# 6. 配置指纹
grep -nE '^(model_engine|trainer):|trainer_mode|storage_backend|name: sglang|strategy: megatron' $RUN/effective-config.yaml
```

`ky.log` 是 `ray job logs` 的流，不是某个进程的日志文件——第 5 步得到的是**跨 4 个节点**的前缀合并结果，同名 actor 在不同节点上共用同一个前缀。

# 晶圆探针台良率空间分布在线监测与盲区抽样纠偏 设计文档

## 1. 项目定位与核心目标

- 应用领域：半导体前道晶圆电性测试（Wafer Sort / CP）在线统计监测与片级放行裁决
- 工程定位：纯 Python 3.11 标准库实现的多模块在线统计服务，结合 SQLite WAL 工艺版本与决策台账持久化，在环形与边缘非均匀抽样条件下输出稳健的片级良率估计、批次漂移告警与放行决策。
- 目标场景：良率工程师、测试工艺工程师与车间自动化调度系统（MES/EAP），用于探针台实时电测流接入、边缘抽检盲区纠偏、异常晶圆拦截以及工艺基线灰度切换与回滚。

## 2. 系统模块划分与调用入口

系统划分为八个物理独立的业务子包，模块间构成有向无环依赖（DAG），跨子包仅通过公开契约（`contracts.py`）与服务门面（`service.py`）衔接，由顶层 `coordinator.py`、`cli.py` 与 `http_api.py` 负责流程编排与对外暴露。

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `die_stream_ingest` | 电测晶粒流接入、异构量纲换算、晶圆图步长视图解包、迟到片缓冲与电性缺失三态标注 | `POST /api/v1/wafers/evaluate` / `POST /api/v1/wafers/withdraw` | `src/wafer_probe_stat/die_stream_ingest/contracts.py`, `src/wafer_probe_stat/die_stream_ingest/service.py` | `tests/test_die_stream_ingest.py` |
| `radial_moments_engine` | 环形分区单趟流式均值、方差、协方差归约与多站探针簇标签对齐 | 内部编排调用 / `CLI bench` | `src/wafer_probe_stat/radial_moments_engine/contracts.py`, `src/wafer_probe_stat/radial_moments_engine/service.py` | `tests/test_radial_moments_engine.py` |
| `wafer_scale_norm` | 径向分区尺度归一、平移与缩放一致性校验、异常极值截断与多通道权重融合 | 内部编排调用 / `CLI fuzz` | `src/wafer_probe_stat/wafer_scale_norm/contracts.py`, `src/wafer_probe_stat/wafer_scale_norm/service.py` | `tests/test_wafer_scale_norm.py` |
| `blindspot_ipw_corrector` | 边缘抽样盲区权重纠偏、有效样本量诊断与稀疏环形分区平滑收缩 | `POST /api/v1/wafers/evaluate` | `src/wafer_probe_stat/blindspot_ipw_corrector/contracts.py`, `src/wafer_probe_stat/blindspot_ipw_corrector/service.py` | `tests/test_blindspot_ipw_corrector.py` |
| `yield_logit_calibrator` | 风险得分概率映射、极端数值保护、历史置信度校准与分布外异常晶圆拒判 | `POST /api/v1/wafers/evaluate` | `src/wafer_probe_stat/yield_logit_calibrator/contracts.py`, `src/wafer_probe_stat/yield_logit_calibrator/service.py` | `tests/test_yield_logit_calibrator.py` |
| `lot_drift_sentinel` | 批次滑窗空间分布漂移监测、退化窗口保护、因果时间截断与撤回重算 | `GET /api/v1/lots/<lot_id>/summary` | `src/wafer_probe_stat/lot_drift_sentinel/contracts.py`, `src/wafer_probe_stat/lot_drift_sentinel/service.py` | `tests/test_lot_drift_sentinel.py` |
| `lot_disposition_arbiter` | 漏检停线控制与边缘抽样良率保护之间的多目标裁决及台账落盘 | `POST /api/v1/wafers/evaluate` / `GET /api/v1/decisions` | `src/wafer_probe_stat/lot_disposition_arbiter/contracts.py`, `src/wafer_probe_stat/lot_disposition_arbiter/service.py` | `tests/test_lot_disposition_arbiter.py` |
| `fab_policy_wal` | SQLite WAL 工艺基线版本库、乐观锁发布、灰度与回滚控制、漂移检查点与决策幂等台账 | `GET /api/v1/policies/active` / `POST /api/v1/policies/publish` / `POST /api/v1/policies/rollback` | `src/wafer_probe_stat/fab_policy_wal/contracts.py`, `src/wafer_probe_stat/fab_policy_wal/service.py` | `tests/test_fab_policy_wal.py` |
| `causal_replay_engine` | 误测片撤回的因果窗口重算、可断点续算的重放任务、临时扣留规划与放行清单、同版基线锁定及乱序回放等价校验 | `POST /api/v1/wafers/withdraw` / `POST /api/v1/lots/<lot_id>/replay/resume` / `GET /api/v1/lots/<lot_id>/release-manifest` | `src/wafer_probe_stat/causal_replay_engine/contracts.py`, `src/wafer_probe_stat/causal_replay_engine/service.py`, `src/wafer_probe_stat/causal_replay_engine/hold_planner.py` | `tests/test_causal_replay_engine.py` |

## 3. 跨模块状态与版本传播链路

1. `fab_policy_wal` 在 SQLite WAL 事务中发布探针台环形基线、校准参数、漂移门限与放行规则，每次发布生成单调递增版本号 `version` 与内容摘要 `policy_hash`。
2. `wafer_scale_norm`、`blindspot_ipw_corrector`、`yield_logit_calibrator` 与 `lot_drift_sentinel` 均绑定同一事务快照的 `(version, policy_hash)` 执行计算，其内部缓存键包含完整版本摘要。
3. 当工艺基线升级、灰度切换或回滚至历史版本时，`fab_policy_wal` 校验乐观锁 `expected_version` 并清理过期版本的漂移检查点，下游模块自动丢弃旧版缓存状态。
4. `lot_disposition_arbiter` 以 `(wafer_id, payload_digest, policy_version)` 作为幂等键写入决策台账；当迟到片重测或误测晶圆被撤回时，系统沿因果事件时间窗回溯刷新批次漂移基线并标记受影响的历史快照。

## 4. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 高偏置电性通道与零方差针道 | 常规平方和估计丢失精度，恒定针道导致除零异常 | 采用单趟偏移锚定归约与零方差下限保护，恒定通道安全降级并输出诊断码 | `src/wafer_probe_stat/radial_moments_engine/service.py` | `tests/test_radial_moments_engine.py::TestRadialMomentsEngine::test_large_offset_variance_stability_and_zero_variance_guard` |
| 极端风险得分与分布外晶圆 | 概率变换溢出，异常工况晶圆因高原始分被误放行 | 对极大极小风险分采用分段防溢出映射，并叠加分布外距离与覆盖度拒判门限 | `src/wafer_probe_stat/yield_logit_calibrator/service.py` | `tests/test_yield_logit_calibrator.py::TestYieldLogitCalibrator::test_extreme_logits_no_overflow_underflow` |
| 异构量纲混合与边缘稀疏抽样 | 单位量级差异掩盖关键通道，边缘低抽检率导致良率高估或方差放大 | 统一量纲后分区标准化，边缘环采用有界抽样纠偏与稀疏环平滑收缩 | `src/wafer_probe_stat/blindspot_ipw_corrector/service.py` | `tests/test_blindspot_ipw_corrector.py::TestBlindspotIPWCorrector::test_edge_blindspot_ipw_debias_and_eb_shrinkage` |
| 转置晶圆图布局与乱序迟到片 | 步长错位引起坐标偏移，未来电测数据泄漏至早期批次判断 | 晶圆图视图按显式行列步长解包，批次窗口按事件时间截断并支持撤回重算 | `src/wafer_probe_stat/die_stream_ingest/service.py` | `tests/test_die_stream_ingest.py::TestDieStreamIngest::test_transposed_strided_wafer_map_and_causal_cutoff` |
| 多站探针顺序重排与分批等价 | 输入顺序或批大小变化导致统计量与归一化输出漂移 | 归约合并满足结合与交换一致，单晶粒与混批推理共享锁定基线；簇评估执行最优二分对齐 | `src/wafer_probe_stat/wafer_scale_norm/service.py` | `tests/test_wafer_scale_norm.py::TestWaferScaleNorm::test_single_vs_mixed_batch_normalization_invariance` |
| 工艺回滚与并发提交冲突 | 过期版本覆盖新基线，旧版漂移状态污染新版裁决 | 写操作强制核验预期版本号，回滚同步失效旧版漂移检查点与模块缓存 | `src/wafer_probe_stat/fab_policy_wal/service.py` | `tests/test_fab_policy_wal.py::TestFabPolicyWal::test_policy_rollback_invalidates_stale_checkpoints_and_rejects_stale_version` |

## 5. 核心一致性与工程不变式

- **流批与重排一致性**：同一晶圆晶粒集无论逐条送入、任意分块还是随机打乱输入顺序，各环形分区统计量、标准化结果与放行概率均保持一致。
- **因果时间隔离**：按事件时间查询任意历史切面时，晚于切面时间的电测片不会影响该切面的漂移判定。
- **版本单调与幂等台账**：相同晶圆电测负载在同一工艺版本下重复评估不会产生重复放行记录，版本切换后重新评估则产出带新版本号的独立快照。

## 5A. 误测片撤回与因果重算不变式

`causal_replay_engine` 围绕“探针台撤回误测片”这一事件，落实以下可验证的工程不变式：

1. **撤回后批次查询报出仍可放行的晶圆**：撤回把误测片的特征快照与决策行标记 `retracted`，`GET /api/v1/lots/<lot_id>/release-manifest` 只汇总当前有效（未撤回、未被重算取代、动作为 `RELEASE` 且未被临时扣留）的晶圆；撤回片与扣留片绝不进入放行清单。
2. **漂移重算带动后续片改判、早于撤回片的原判照旧**：撤回时刻 `recalculate_from_ts` 之后的下游片进入因果重放，按重算后的滑窗漂移重新裁决；严格早于撤回时刻的晶圆在因果上不受影响，其旧决策仅在 `event_ts >= boundary` 范围外被保留（决策取代 SQL 带边界条件），逐片断言原判不变。
3. **并发换版时同版基线**：重放任务在创建时固化 `(policy_version, policy_hash)`，任务内每次漂移计算与裁决都经 `get_policy_version(job.policy_version)` 取同一快照并校验哈希；即使期间发布了新基线，已建任务仍按旧版基线完成。换版后新到晶圆的评估才使用新版。协调器以单把 `RLock` 串行化评估、发布、撤回与重放，任何一次放行的漂移与判定不会跨版拼接。
4. **中断恢复与撤回幂等**：重放进度（`processed_wafer_ids`、`last_processed_ts`、状态机 `PENDING/RUNNING/COMPLETED`）逐片落盘，`step_budget` 可模拟中断后续算，已处理片不重复出判；`wafer_withdrawals` 表对 `(lot_id, wafer_id)` 建主键，重复撤回返回首个任务且 `idempotent=true`，撤回只生效一次。
5. **重算期间先扣哪些片（避免整批扣留拖住出站）**：`ReplayHoldPlanner` 只在“当前本可放行”的下游片中，按逃逸风险（校准缺陷概率降序、漂移严重度、事件时间、片号）选风险最高的 `replay_hold_quota` 张做 `PROVISIONAL_HOLD`；工程扣留/停线/复测片本就无法出站，不占用扣留名额；早于撤回片的晶圆永不被扣留。其余可放行片保持可出站，待重放追平后自动解除门控（任务完成清空 `replay_gates`）。
6. **乱序电测回放与全量复算终态一致且资源不超标**：增量重放与 `durable_full_recompute` 复用完全相同的逐片计算与持久化步骤，前者只处理受影响后缀（确定性的真子集，逐片步数严格不多于全量），因此逐片工作集不超过全量复算；`verify_replay_against_full_recompute` 同时断言终态裁决逐片一致、后缀为子集，并输出墙钟与 `tracemalloc` 峰值对比。固定的任务/前缀建账开销与批量无关，逐片成本与峰值内存均在有界裕量内。

### 5A.1 新增持久化表与状态

| 表 | 主键 | 职责 |
|---|---|---|
| `wafer_feature_snapshots` | `(lot_id, wafer_id)` | 首评时固化的确定性逐片特征，重放无需重解析原始晶粒流；`retracted` 标记撤回 |
| `wafer_withdrawals` | `(lot_id, wafer_id)` | 撤回登记，主键保证重复撤回只生效一次并关联首个重放任务 |
| `replay_jobs` | `job_id` | 可断点续算的重放任务（状态机、已处理片、扣留片、取代计数、同版基线） |
| `replay_gates` | `(lot_id, wafer_id)` | 重放期间的片级门控（临时扣留/可放行/版本不符跳过/已定稿） |
| `decision_snapshots` 新增列 | — | `superseded_by_job`、`replay_seq` 区分被某次重算取代的历史裁决与当前有效裁决 |

## 6. 当前范围与运行边界

- 纯 Python 3.11 标准库离线运行，不依赖外部数据库、GPU 或第三方科学计算包。
- 不包含探针台硬件底层 GPIB/SECS-GEM 串口驱动与机台机电控制指令。

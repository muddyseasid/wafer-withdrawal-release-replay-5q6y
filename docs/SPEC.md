# 晶圆探针台良率空间分布在线监测与盲区抽样纠偏 数据契约与运行规约

## 1. 径向分区与基础量纲约定

系统将单张 300mm 晶圆划分为四个互斥径向分区（按归一化半径 $r \in [0, 1]$ 划定）：

| 分区标识 | 归一化半径区间 | 典型抽检特性 |
|---|---|---|
| `center` | `[0.00, 0.45)` | 高密度主测区，覆盖稳定 |
| `mid_ring` | `[0.45, 0.72)` | 中密过渡区 |
| `outer_ring` | `[0.72, 0.90)` | 降采样外环区 |
| `edge_bevel` | `[0.90, 1.00]` | 稀疏边缘区，易出现边缘良率衰减与探针接触不良 |

电性参数在接入阶段统一换算为标准基础单位：

| 逻辑通道 | 标准字段名 | 标准单位 | 允许输入单位 |
|---|---|---|---|
| 阈值电压 | `vth_mv` | `mV` | `V`, `mV`, `uV` |
| 静态漏电流 | `iddq_ua` | `uA` | `mA`, `uA`, `nA` |
| 导通电阻 | `rds_ohm` | `ohm` | `kohm`, `ohm`, `mohm` |

## 2. 电性读数三态约定

每条晶粒通道观测值必须归入以下三种状态之一，避免缺失值、卡死读数与真实零值混淆：

| 状态枚举 | 含义 | 统计处理方式 |
|---|---|---|
| `OBSERVED` | 有效有限电性读数 | 计入分区统计、归一化与良率估计 |
| `MISSING_NOT_MEASURED` | 跳测或未下针位点（`null`、`""`、`SKIP`、`UNPROBED`、`-`） | 不计入电性均值/方差分子分母，计入分区抽样覆盖度与实测倾向调整 |
| `SENSOR_STUCK_SENTINEL` | 探针开路/短路卡死哨兵（如 `-9999`、`99999`、`NaN`、`Inf` 或通道连续卡死） | 移出电性统计与良率分子分母，单列卡死计数并触发诊断原因码 |

## 3. 晶圆电测输入与决策输出契约

### 3.1 晶圆评估请求（`POST /api/v1/wafers/evaluate`）

```json
{
  "lot_id": "LOT-202612-A01",
  "wafer_id": "WAF-202612-001",
  "event_ts": "2026-12-08T08:15:00+08:00",
  "arrival_ts": "2026-12-08T08:16:30Z",
  "site_head_id": "HEAD_0",
  "dies": [
    {
      "die_id": "D-01-01",
      "x": 1,
      "y": 1,
      "ring": "center",
      "passed": true,
      "channels": {"vth": 0.421, "iddq": 8.4, "rds": 41.8},
      "units": {"vth": "V", "iddq": "uA", "rds": "ohm"},
      "propensity": 0.92
    }
  ]
}
```

时间字段接受 ISO-8601 字符串（含 `Z` 或时区偏移）或 UTC Unix 秒数，接入层统一归一为 UTC 时间戳。

### 3.2 晶圆图网格视图输入

当电测数据以一维缓冲区配合二维形状和步长提供时，采用 `(rows, cols, row_stride, col_stride, offset)` 显式寻址坐标 `(r, c)`；转置布局或间隔切片须与等价连续拷贝产生逐晶粒一致的解析结果。

### 3.3 放行裁决动作与原因码

| 动作枚举 (`action`) | 适用业务场景 |
|---|---|
| `RELEASE` | 纠偏后良率与校准失效概率均处于安全区间，且无分布外与批次高漂移风险 |
| `RETEST_EDGE` | 边缘有效样本量偏低或校准失效概率处于灰区，建议补测边缘环后再复核 |
| `HOLD_ENGINEERING` | 触发分布外异常、严重通道偏移、覆盖度严重不足或高失效概率，需工艺工程师介入 |
| `STOP_LOT` | 连续批次滑窗漂移达停线阈值或极端全片失效，立即暂停当前批次继续流片 |

常见诊断原因码：

- `CALIBRATED_RISK_LOW` / `CALIBRATED_RISK_GRAY` / `CALIBRATED_RISK_HIGH`
- `EDGE_SAMPLE_SPARSE_PRESERVED`（边缘稀疏抽检经平滑校正后避免误扣留）
- `EDGE_EFFECTIVE_N_LOW`（边缘有效样本量低于保护阈值，建议边缘补测）
- `OOD_ENERGY_EXCEEDED` / `OOD_ZSCORE_EXCEEDED` / `RING_COVERAGE_TOO_LOW`
- `LOT_DRIFT_WARN` / `LOT_DRIFT_ALERT` / `CONSECUTIVE_LOT_DRIFT_STOP`
- `CONSTANT_CHANNEL_DETECTED` / `STUCK_SENSOR_FILTERED`
- `EMPTY_DRIFT_WINDOW` / `ALL_PASS_DEGENERATE` / `ALL_FAIL_DEGENERATE`
- `LATE_WAFER_ACCEPTED` / `WAFER_WITHDRAWN_REPLAYED` / `REPLAY_POLICY_VERSION_SKIPPED`

## 4. 工艺版本与回滚接口规约

- `POST /api/v1/policies/publish` 需提供 `expected_version` 与待变更字段；若数据库中当前激活版本与 `expected_version` 不符，返回 HTTP `409 Conflict` 与 `VERSION_CONFLICT` 错误码。
- `POST /api/v1/policies/rollback` 需提供 `expected_version` 与 `target_version`；回滚成功后生成新版本记录或恢复目标活跃状态，同时清理不匹配新版本摘要的历史漂移检查点。
- `POST /api/v1/wafers/withdraw` 标记指定晶圆已撤回，从对应批次滑窗移除其贡献并重算该事件时刻之后的漂移状态。撤回是幂等的：同一晶圆重复撤回返回首个重放任务且不重复生效；返回体包含重放任务 `job_id`、临时扣留计划 `hold_plan` 与重放报告 `replay`。
- `POST /api/v1/lots/<lot_id>/replay/resume` 按可选 `step_budget` 断点续算未完成的因果重放任务；不传 `job_id` 时自动选取该批次首个未完成任务。
- `GET /api/v1/lots/<lot_id>/replay/jobs` 列出批次下的重放任务及其状态（`PENDING`/`RUNNING`/`COMPLETED`）。
- `GET /api/v1/lots/<lot_id>/release-manifest` 返回撤回/重放后仍可放行的晶圆清单（含撤回片、临时扣留片与每张放行片的门控状态）。
- 重放任务在创建时锁定 `(policy_version, policy_hash)`；并发换版期间，同一重放任务的漂移计算与裁决始终使用锁定的同版基线，版本不符的历史片标记 `SKIPPED_VERSION_MISMATCH` 并保持门控直到重新评估。
- 重算期间的临时扣留仅作用于撤回时刻之后、当前本可 `RELEASE` 的下游片，按校准缺陷概率等逃逸风险指标取风险最高的 `replay_hold_quota`（默认 3）张；早于撤回片的晶圆与本就无法出站的扣留/停线/复测片不占用扣留名额。
- 乱序电测回放（仅重算受影响后缀）与全量复算的终态裁决必须逐片一致；增量重放处理的晶圆数为全量的子集，逐片计算与持久化步骤完全相同，因此逐片工作集与峰值内存不超过全量复算（固定任务建账开销与批量无关）。可通过 `python3 -m wafer_probe_stat.cli replay-check` 复现该等价与资源对比。

## 5. 数值稳定性与性能运行目标

- 高偏置电性样本（基准偏置量级达 $10^9$）下，流式均值与方差与高精度参考值偏差须保持在 $10^{-6}$ 以内，不得产生负方差或 `NaN`。
- 风险得分在 $[-1000, +1000]$ 范围内不得触发浮点上溢、下溢除零或异常中断。
- 在标准单核 Python 3.11 环境下，`bench --items 600` 应在 2 秒内完成并输出墙钟耗时、P95 延迟与峰值内存统计。

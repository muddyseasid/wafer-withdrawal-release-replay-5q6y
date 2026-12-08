> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 晶圆探针台良率空间分布在线监测与盲区抽样纠偏（`wafer_probe_stat`）

面向半导体前道晶圆电性测试（Wafer Sort / CP）场景的纯 Python 3.11 标准库在线统计与放行裁决服务。系统接收探针台按环形与边缘抽检策略采集的晶粒电测流，完成迟到片重排与电性缺失三态区分、单趟流式统计归约、径向分区尺度归一、边缘盲区抽样偏置纠偏、风险概率校准与分布外拒判、批次空间漂移监测及片级放行决策，并通过 SQLite WAL 持久化工艺基线版本与幂等决策台账。

## 运行环境

- Python 3.11+（仅依赖 Python 标准库，无第三方包与联网装包步骤）
- 容器镜像支持多架构（含 Apple Silicon `linux/arm64` 与 `linux/amd64`）
- 支持只读源码目录运行，所有运行期数据库与状态文件默认写入 `DATA_DIR` 或系统临时目录

## 快速启动

### 本地 CLI 运行

```bash
# 端到端业务演示
PYTHONPATH=src python3 -m wafer_probe_stat.cli demo

# 吞吐、P95 时延与峰值内存基准测试
PYTHONPATH=src python3 -m wafer_probe_stat.cli bench --items 600

# 随机切分、极端数值与乱序撤回稳健性校验
PYTHONPATH=src python3 -m wafer_probe_stat.cli fuzz --seed 42 --iterations 40

# 乱序因果回放 vs 全量复算的终态一致性与耗时/峰值内存对比
PYTHONPATH=src python3 -m wafer_probe_stat.cli replay-check --wafers 30

# 启动 HTTP 服务（默认监听 0.0.0.0:8000）
PYTHONPATH=src python3 -m wafer_probe_stat.cli serve --host 0.0.0.0 --port 8000
```

### 容器化部署

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18345/healthz
curl -fsS http://127.0.0.1:18345/routes
```

### 运行测试套件

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 目录结构

```text
.
├── config/defaults.json              # 默认探针台基线参数与放行策略配置
├── docs/DESIGN.md                    # 系统架构、模块职责与一致性设计
├── docs/SPEC.md                      # 数据契约、错误码与业务运行规约
├── src/wafer_probe_stat/
│   ├── coordinator.py                # 跨子系统端到端编排器
│   ├── cli.py                        # 命令行入口（demo / bench / fuzz / serve）
│   ├── http_api.py                   # 标准库多线程 HTTP API 服务
│   ├── die_stream_ingest/            # 晶粒电测流接入、晶圆图步长视图与迟到缓冲
│   ├── radial_moments_engine/        # 环形分区单趟流式统计与多站通道对齐
│   ├── wafer_scale_norm/             # 径向尺度归一与异常读数截断
│   ├── blindspot_ipw_corrector/      # 边缘抽样盲区纠偏与稀疏环平滑估计
│   ├── yield_logit_calibrator/       # 风险概率校准与分布外拒判
│   ├── lot_drift_sentinel/           # 批次滑窗空间漂移监测与回溯清理
│   ├── lot_disposition_arbiter/      # 放行、复测、工程扣留与停线裁决
│   ├── causal_replay_engine/         # 撤回因果重算、断点续算、临时扣留规划与放行清单
│   └── fab_policy_wal/               # SQLite WAL 工艺版本管理与幂等决策台账
└── tests/                            # 分模块单元测试与 CLI/HTTP 集成测试
```

## 主要 HTTP 接口

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/healthz` | 服务健康与存储状态探针 |
| `GET` | `/routes` | 列出所有可用接口路由 |
| `GET` | `/api/v1/policies/active` | 查询当前生效工艺基线版本与哈希 |
| `POST` | `/api/v1/policies/publish` | 基于乐观锁发布新版工艺基线或灰度版本 |
| `POST` | `/api/v1/policies/rollback` | 回滚至历史工艺版本并清理旧版漂移缓存 |
| `POST` | `/api/v1/wafers/evaluate` | 提交单晶圆电测流并生成片级放行裁决 |
| `POST` | `/api/v1/wafers/withdraw` | 撤回迟到或误测晶圆并触发幂等因果窗口重算（含临时扣留计划） |
| `POST` | `/api/v1/lots/<lot_id>/replay/resume` | 断点续算未完成的因果重放任务 |
| `GET` | `/api/v1/lots/<lot_id>/replay/jobs` | 列出批次重放任务与状态 |
| `GET` | `/api/v1/lots/<lot_id>/release-manifest` | 查询撤回/重放后仍可放行的晶圆清单 |
| `GET` | `/api/v1/lots/<lot_id>/summary` | 查询批次滑窗漂移状态、统计摘要与放行清单 |
| `GET` | `/api/v1/decisions` | 查询持久化决策台账记录 |

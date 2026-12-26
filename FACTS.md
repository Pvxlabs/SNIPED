## Core Modules & Entry Points
- Rust workspace 包含 `sniped-core`、`sniped-market`、`sniped-auth`、`sniped-arena`、`sniped-server` 五个 crate。
- `sniped-auth` 位于 `rust/crates/sniped-auth/src/`，提供 `service`、`jwt`、`password`、`memory`、`postgres` 模块及 register/login/refresh/logout/me 流程。
- `sniped-arena` 局内撮合引擎核心在 `engine.rs`，配套 `features.rs`、`formula.rs`、`provider.rs`、`types.rs`。
- `sniped-server` 路由在 `src/{auth_handlers,arena_handlers,agent_handlers,stream,state}.rs`，`main.rs` 为二进制入口。
- 前端图表仍由 `apps/game/src/arena/PerpetualArena.tsx` 驱动 `OpenMarketChart.tsx`，纯函数视口在 `chart-viewport.ts`。
- Python 侧 K 线路由在 `services/game-service/src/deep_liquidity_game_service/api/arena.py`，行情切片在 `packages/market-provider/src/deep_liquidity_market/hot_perp.py`。

## Environment & Data Paths
- Rust 构建缓存使用 `CARGO_TARGET_DIR=/lab/cache/sniped-rust-target`。
- Rust 门禁命令：`cargo check --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace`、`cargo build --release --bin sniped-server`。
- 数据库集成测试依赖 `TEST_DATABASE_URL`，未设置时相关用例默认跳过。
- 运行环境保留 `GAME_SERVICE_MARKET_SOURCE=hot_perp`、`DEEP_HOT_PARQUET_DATE=2026-12-23` 与 CORS 来源 `http://100.77.218.95:5173`。
- 网关日志写入 `/tmp/deep-liquidity-stack/gateway.log`，`api-gateway` 以 `nohup setsid ... </dev/null` 启动脱离进程组。

## Current Version & Runtime State
- 最新提交 `433886a`（`feat(rust): complete SNIPED V2 M2 auth, arena engine, and incremental WS stream`）已推送至 `origin/main`。
- 本次仅改动 `rust/`，未修改 `services/`、`packages/`、`apps/`，未重启 P620 运行服务，无残留 `sniped-server` 进程。
- `cargo test --workspace` 51/51 通过：auth 12、arena 10、server 5、core 4、market 20；clippy 0 warning。
- 既有 `api-gateway` 仍运行（PID 943955，已脱离 Loop 进程组），CORS 预检返回 200。
- 实测 `/api/v1/arena/candles?tf=1m&limit=120` 返回 MSTR-USDT 62 根、BTC-USDT 63 根且时间单调，末收盘价与实时 tick 一致。
- 前端 `tsc --noEmit`、`vitest run`（15 文件 60 用例）与 `npm run build` 通过；后端 Python pytest 全通过。

## Key Decisions & Conclusions
- 鉴权零迁移直连既有 Alembic schema（`users`/`user_profiles`/`user_sessions`/`audit_logs`/`achievements` 等），无 DB 时使用完整内存后端。
- 密码用 Argon2id（m=65536,t=3,p=4,hash_len=32,salt_len=16），JWT 用 HS256（`iss=deep-liquidity-auth`），已用 Python `argon2-cffi` 与 PyJWT 交叉验证。
- 刷新轮换会撤销旧 session 使旧 access/refresh 失效，logout 撤销 session 并写审计；资料更新仅允许 `display_name`/`avatar_url`，未知字段 422。
- Agent Key 使用 `dl_ak_` 前缀、`arena_agent` 与 `scope=arena:agent`，仅可访问 Arena 路由且不可再签发 key。
- Arena 规则：空仓 FLAT 不计时，开仓后 60s 倒计时到期按 `MAX HOLD 60s` 平仓并 `TIME_UP` 结算，弹匣上限 5 发。
- PostgreSQL 实连未在测试中触发（遵守不触碰运行中服务），SQL 已按 Alembic schema 核对并通过 `sqlx` 编译，完整流程由内存后端集成测试覆盖。
- 图表沿用锚点滚轮缩放、拖动平移、手动浏览态、`LIVE ⇥`/双击回实时、价格轴缩放，短历史不留左侧空白，右下角按框架显示 `1s`/`1m`。
- `_window_bars` 起点为负时不从尾部回绕取数，`_current_index` 将 `base_offset` 提到 3600，`arena.py` 令 `limit`≤300 并先排序截断保证 `ts_ns` 严格单调。

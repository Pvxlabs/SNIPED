## Core Modules & Entry Points
- Rust workspace 包含 `sniped-core`、`sniped-market`、`sniped-auth`、`sniped-arena`、`sniped-server` 五个 crate。
- `sniped-auth` 位于 `rust/crates/sniped-auth/src/`，提供 `service`、`jwt`、`password`、`memory`、`postgres` 模块及 register/login/refresh/logout/me 流程。
- `sniped-arena` 局内撮合引擎核心在 `engine.rs`，配套 `features.rs`、`formula.rs`、`provider.rs`、`types.rs`。
- `sniped-server` 路由在 `src/{auth_handlers,arena_handlers,agent_handlers,stream,state}.rs`，`main.rs` 为二进制入口。
- 前端图表由 `apps/game/src/arena/PerpetualArena.tsx` 驱动 `OpenMarketChart.tsx`，视口纯函数在 `chart-viewport.ts`，Canvas 绘制引擎在 `arena/chart-canvas.ts`。
- 前端增量流客户端在 `apps/game/src/api/arena-ws.ts`，导出纯 reducer `applyArenaStreamDelta` 与 `ArenaStreamClient`。
- Python 侧 K 线路由在 `services/game-service/src/deep_liquidity_game_service/api/arena.py`，行情切片在 `packages/market-provider/src/deep_liquidity_market/hot_perp.py`。

## Environment & Data Paths
- Rust 构建缓存使用 `CARGO_TARGET_DIR=/lab/cache/sniped-rust-target`。
- Rust 门禁命令：`cargo check --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace`、`cargo build --release --bin sniped-server`。
- 数据库集成测试依赖 `TEST_DATABASE_URL`，未设置时相关用例默认跳过。
- 运行环境保留 `GAME_SERVICE_MARKET_SOURCE=hot_perp`、`DEEP_HOT_PARQUET_DATE=2026-12-23` 与 CORS 来源 `http://100.77.218.95:5173`。
- 网关日志写入 `/tmp/deep-liquidity-stack/gateway.log`，`api-gateway` 以 `nohup setsid ... </dev/null` 启动脱离进程组。
- 前端测试/构建命令：`npx tsc --noEmit`、`vitest run`、`VITE_*= npm run build`（空值内联以走 runtime-config 推导）。

## Current Version & Runtime State
- 最新提交 `1d97a0a`（`feat(game): M3 arena incremental WS stream and DPR canvas chart engine`）已推送至 `origin/main`，前序为 `433886a`（M2 Rust auth/arena/WS）。
- M3 仅改动 `apps/game/` 前端代码与测试，未触碰 Rust/Python 后端，未重启 P620 运行服务，无残留 `sniped-server` 进程。
- 前端门禁通过：`tsc --noEmit` 无错，`vitest run` 19 文件 86/86 通过（新增 `arena-ws.test.ts`、`chart-canvas.test.ts`），`npm run build` 产物 `index-BT0TLjuo.js` 322.52 kB（gzip 97.22 kB）、CSS 106.08 kB（gzip 19.28 kB）。
- Rust 侧门禁通过：`cargo test --workspace` 51/51（auth 12、arena 10、server 5、core 4、market 20），clippy 0 warning。
- 既有 `api-gateway` 仍运行（PID 943955，已脱离 Loop 进程组），CORS 预检返回 200。
- 实测 `/api/v1/arena/candles?tf=1m&limit=120` 返回 MSTR-USDT 62 根、BTC-USDT 63 根且时间单调，末收盘价与实时 tick 一致；后端 Python pytest 全通过。

## Key Decisions & Conclusions
- 鉴权零迁移直连既有 Alembic schema（`users`/`user_profiles`/`user_sessions`/`audit_logs`/`achievements` 等），无 DB 时使用完整内存后端。
- 密码用 Argon2id（m=65536,t=3,p=4,hash_len=32,salt_len=16），JWT 用 HS256（`iss=deep-liquidity-auth`），已用 Python `argon2-cffi` 与 PyJWT 交叉验证。
- 刷新轮换会撤销旧 session 使旧 access/refresh 失效，logout 撤销 session 并写审计；资料更新仅允许 `display_name`/`avatar_url`，未知字段 422。
- Agent Key 使用 `dl_ak_` 前缀、`arena_agent` 与 `scope=arena:agent`，仅可访问 Arena 路由且不可再签发 key。
- Arena 规则：空仓 FLAT 不计时，开仓后 60s 倒计时到期按 `MAX HOLD 60s` 平仓并 `TIME_UP` 结算，弹匣上限 5 发。
- PostgreSQL 实连未在测试中触发（遵守不触碰运行中服务），SQL 已按 Alembic schema 核对并通过 `sqlx` 编译，完整流程由内存后端集成测试覆盖。
- 增量流默认优先 WS `/api/v1/arena/stream`，收到首帧 `snapshot` 后暂停 250ms HTTP 轮询；断连/不可用/无 WebSocket 环境自动回退 HTTP 轮询且不弹错误模态。
- `applyArenaStreamDelta` 支持 `prev_bar` 按时间戳回写、`bar` 同秒更新/跨秒追加、300 根裁剪、`state` 合并、`new_events` 按 id 去重；`ArenaStreamClient` 用 15s ping/pong 与指数退避重连。
- LONG/SHORT/CLOSE/技能仍走 HTTP POST 并立即应用权威快照；图表高频几何绘制迁至 DPR-aware Canvas（rAF 合并重绘），上层保留轻量 SVG 承载入场/保本/TP/SL/最新价/十字线与碎裂特效，`.arena-level-tags-layer` 保持最上层。
- 既有红线保留：3 个大操作按钮、Y 轴仅由可见 K 线高低点 Auto-Fit、半透明贴边标签、TACTICAL SKILLS 与工具条样式、SystemErrorModal、1S/1M 切换、锚点缩放/平移/价格轴拖曳/LIVE 均未改动。
- `_window_bars` 起点为负时不从尾部回绕取数，`_current_index` 将 `base_offset` 提到 3600，`arena.py` 令 `limit`≤300 并先排序截断保证 `ts_ns` 严格单调。

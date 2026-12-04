<h1 align="center">单台 DGX Spark 上的 Qwen3.8 Flash Next（TensorFold）</h1>

<p align="center">
  <sub>上游配方由 <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a> 维护 · 本仓库是其 fork</sub>
</p>

> **语言：** 本文是默认的中文版；英文版见 [`README.en.md`](README.en.md)。
> **本 fork 的差异：** 引擎为 TensorFold **v1.3.8**（`fb00ac31`）+ 补丁 `0002`–`0017`，在 138 / 139 两台 Spark 上以
> `PARALLEL=4` 提供服务。相比上游多三个补丁：`0016`（流被扣住期间的心跳）、`0017`（grammar 编译上限可配 + `libtfgrammar`
> 源码编译），另采用上游 PR #94 的 v1.3.8 移植与 Spark 优化栈（`0014`/`0015`）。细节都在 [`CHANGELOG.md`](CHANGELOG.md)。

服务 **[`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)**
（NVFP4 专家 + MXFP8 attention/共享专家，NVIDIA 的量化感知蒸馏版本，按模型卡接近 bf16），revision `b9ce18a6`，约 96 GiB，
开着视觉加载约需 81 GiB 内存。单 GPU，**262,144 token** 原生窗口（本引擎无 YaRN），并发由 `PARALLEL` 决定。

## 快速开始

```bash
git clone https://github.com/eug3/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
./start.sh          # 首次会构建镜像并下载 checkpoint；之后直接加载
```

```bash
curl -s http://<spark-ip>:8888/v1/models
curl -s http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next",
  "messages": [{"role": "user", "content": "写一个 Python 斐波那契函数。"}],
  "max_tokens": 1000 }'
```

任何 OpenAI 客户端都可用（`base_url=http://<spark-ip>:8888/v1`，模型名 `Qwen3.8-Flash-Next`）。模型先思考再回答，
`max_tokens` 要给够；`"draft": false` 关闭草稿作为对照。常用命令：`./start.sh restart`、`./stop.sh`、
`docker logs -f qwen38-flash-next-tf`、`curl http://<spark-ip>:8888/health`。

## 性能

`tools/bench_streams.py`（greedy，`--streams 1,2,4 --sizes 5000,12000,40000 --reps 3`），同机同日、`PARALLEL=4`、fp8 KV：

| 项目 | v1.2.7 + 13 补丁 | **v1.3.8 + `0002`–`0017`** | 变化 |
| --- | ---: | ---: | ---: |
| prefill 4.0k / 9.5k / 31.5k token（tok/s） | 2,434 / 2,483 / 2,431 | **2,621 / 2,795 / 2,837** | **+8% / +13% / +17%** |
| 31.5k prompt 首 token | 12.94 s | **11.08 s** | −1.9 s |
| decode prose 1 / 2 / 4 路（合计 tok/s） | 61.1 / 116.0 / 202.3 | 61.2 / 119.1 / 214.2 | +0% / +3% / +6% |
| decode code 1 / 2 / 4 路（合计 tok/s） | 53.4 / 99.4 / 177.8 | 52.6 / 101.2 / 185.0 | −2% / +2% / +4% |

另一台（139，`PARALLEL=4`）：prose 59.3 / 215.0、code 50.3 / 185.6 tok/s（1 / 4 路），prefill 2,589 / 2,881 tok/s。

**Sense 类负载**（采样 + 思考 high + 强制具名工具调用 + JSON schema，`parallel_tool_calls: false`），两台同刻对拍：
合计 **63.6 / 101.8 / 129.9 / 152.9 tok/s**（1/2/3/4 路）对 70.9 / 106.7 / 133.4 / 155.6，单请求有效速率 33.5/26.9/23.4/20.3
对 35.6/27.9/23.1/20.2 —— **基本持平**。

> **口径：** 采样请求要按**整个请求的墙钟**算速率。被扣住的工具调用会在流尾部留下静默，只看首末数据事件会把旧版算高。
> 本仓库早期「慢 3–8 倍」的结论就是混用了不同时间的线上日志并用了这个错误除数，已作废。

上游 PR #94 在 `PARALLEL=5` 下的同工具实测：prose 62.2 / 172.5 / 253.9、code 53.4 / 148.1 / 224.8 tok/s（1/3/5 路），
prefill 2,750 / 2,906 / 2,699 tok/s（4k/31k/126k）。v1.1.4 的 sparkDash 历史表格另见
[`docs/performance-baseline.md`](docs/performance-baseline.md)（与上面 `bench_streams.py` 的数字**不可直接比较**：prompt 更短、
code 行没关思考）。

## 检查

v1.3.8 + `0002`–`0017`，两台 Spark 全部通过：`tools/exact.py`（538 drafts accepted，与 `"draft": false` 逐字节相同）、
`exact.py --pad 3000`（555 drafts）、`tools/toolcheck.py` 3/3、`tools/visioncheck.py`、`tools/prompt_reuse.py 30000`
（冷 31,557 token 12.2 s，后续轮 99.3%）、`tools/context_boundary.py --context 262144`（16 项）、200k `needle.py`（83.5 s 找到）、
启动窗口自检 1,176/1,176、加载 73 s / 70 s。

逐版本对比：

| 构建 | 补丁 | 对比结论 |
| --- | --- | --- |
| **v1.3.8** | `0002`–`0017` | 对 v1.2.7：prefill +8/+13/+17%，首 token −1.9 s，decode +0~+6%，Sense 负载持平 |
| v1.3.8（PR #94） | `0002`–`0015` | `PARALLEL=5`：prose 253.9 / code 224.8 tok/s（5 路），prefill 2,699 tok/s（126k） |
| v1.3.6 | `0002`–`0005` | 对 v1.3.5：decode ±0.5%、prefill 快 0–0.9% |
| v1.3.5 | `0002`–`0005` | 对 v1.3.4：decode ±0.5%；`WINDOW_CHECK` 单流重复文本快约 25% |
| v1.3.4 | `0002`–`0005` | 对 v1.3.2：都在 0.5% 内；`GATHER_EARLY` 5 流采样 +4.7% |
| v1.3.2 | `0001`–`0005` | 对 v1.3.0：decode ±0.5%，read-out 融合给 prefill +4% |
| v1.2.7 | `0001`–`0004` | 对 v1.1.4：decode +1/+17/+37%，prefill −9/−16/−15% |

每条都能在 [`CHANGELOG.md`](CHANGELOG.md) 找到原始记录。

## 环境要求

- DGX Spark（或 128 GB 统一内存的 GB10），GPU 上没有其他大负载：启动需约 **107 GiB** `MemAvailable`（加载约 81 GiB）。
- Docker + NVIDIA container runtime，当前用户在 `docker` 组。
- 约 **160 GB** 空闲磁盘（checkpoint 96 GiB + 镜像），建议留 100 GB 以上。
- 可选：宿主装 `hf` CLI 并备 token（`ABLIT=1` 需要，其 overlay 是 gated 的）。

## 配置

全部设置见 [`scripts/config.sh`](scripts/config.sh)，可用环境变量或 `start.sh` 旁的 `.env` 覆盖（环境变量优先）。

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `PARALLEL` | `5` | 同时解码的请求数；放不下的被拒。**本仓库部署用 4** |
| `CONTEXT` | `262144` | prompt + 回复窗口，上限即原生窗口（无 YaRN） |
| `KV_DTYPE` | `fp8` | 有损（约 98.8% top-1 一致，池约为 bf16 的 1.8 倍）；`bf16` 精确 |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | 算 KV 池时保留的空闲量；低于此值拒绝启动 |
| `DRAFTS` / `TEMPERATURE` / `TOP_P` / `TOP_K` | `1` / `1.0` / `0.95` / `20` | MTP 草稿与默认采样；请求自身的值优先 |
| `THINKING` / `MAX_TOKENS` | `1` / `32768` | 先思考；请求未指定时的回复预算 |
| `VISION` / `VISION_URLS` | `1` / `0` | 图像；`VISION_URLS=1` 另接受公网 `https://` URL |
| `PDF` | `0` | `1` 时接受 PDF 文档 part（引擎 PDFium 渲染，32 MiB / 16 页，需 `VISION=1`） |
| `VIDEO` | `0` | `1` 时接受 `video_url`（见下节） |
| `TENSORFOLD_MAX_IMAGES` / `TENSORFOLD_IMAGE_TOKENS` | `50` / `16384` | 单请求图像组数与共用行数（单张最多 4,096） |
| `TENSORFOLD_GRAMMAR_COMPILE_MS` | `30000` | **补丁 `0017`**：等待 JSON schema 编译为 grammar 的上限。上游写死 2000 ms，繁忙 Spark 上宽 enum 的 schema 需 2–5 s，超时即 HTTP 400 |
| `TF_FLASHNEXT_CHUNK` / `_CHUNK_SOLO` | `3072` / `4096` | prompt pass 行数（有流解码时 / 独占时） |
| `TF_FLASHNEXT_PROMPT_MX128` | `640` | ≥ 该列宽的 MXFP8 prompt 投影走补丁 `0004` 的 tile；`0` 用精确 kernel |
| `TF_FLASHNEXT_CONFIDENCE` / `_DRAFTS` | `-0.4` / `6` | 草稿链的停止规则与单轮上限（只影响草稿数，不改回复） |
| `TF_FLASHNEXT_ATTN_LANES` / `_FUSED_SPLIT` / `_PDL` / `_READOUT_FUSED` / `_GATHER_EARLY` / `_WINDOW_CHECK` / `_PROMPT_EXPERT_FAST` / `_PREFILL_MTP_LEAN` | `1` | 上游/补丁 `0014`–`0015` 的加速开关，均逐 bit 相同或仅影响 prefill；置 `0` 可回退对比 |
| `TF_FLASHNEXT_PROMPT_FP4_TC` / `_QSA_TC` / `_GDN_WY` / `_MOE_B16` | `0` | 会改变数值的实验开关，默认关 |
| `CHECKPOINT` / `MODEL_REVISION` | `nvfp4` / `b9ce18a6…` | `int4` 本分支不支持；`MODEL_ID` 可指定同格式的其他目录 |
| `ABLIT` | `0` | `1` 服务带 house-qsa 去拒答 overlay 的 checkpoint（gated，需 `HF_TOKEN`） |

## 图像与视频

图像按 OpenAI content part 发送（JPEG / PNG / WebP；单请求最多 50 张、单张 10 MB、合计 64 MB；所有图共用 16,384 行，
单张最多 4,096，`"detail": "low"` 时 256）。引擎自己解码（libjpeg-turbo / libwebp）并在 GPU 上跑 27 层视觉塔（0.84 GiB）。

**视频需显式开启：`VIDEO=1 ./start.sh restart`**（需 `VISION=1`）。引擎按 2 帧/秒采样，每两帧一组；解码由
`libtfvideo.so`（TensorFold 的 `tf_video.c` + 静态 FFmpeg 9.0.2，只带必要解码器与解复用器）完成，库放在
`/opt/tensorfold/libexec/tfvideo`——不在服务器探测的路径上，所以默认 `VIDEO=0` 时 `video_url` 被拒、也不链接 FFmpeg；
`VIDEO=1` 才加进 loader 路径并传 `--vision-video-tokens`。单请求最多 4 段、256 帧/段，与图像共用 50 组 / 16,384 行预算
（全默认约 50 秒素材）。来源是 chai-md 的 PR #90（`patches/0005`）。

> **尚未在 Spark 上实测**：视频补丁可编译（`zig build check-native-cuda-host`）、`zig build video` 能产出库，
> 但没有真实视频请求被服务过；`tools/visioncheck.py` 只覆盖图像。

## `start.sh` 与 `scripts/prepare.sh`

`start.sh` 五步：需要时跑 `prepare.sh` → 校验参数/端口/内存（打错不会动在跑的服务）→ 启动容器 → 监视加载并在
`MemAvailable` 低于 9 GiB 时中止 → 冒烟测试后打印 LIVE。`FOREGROUND=1` 前台运行，`DRY_RUN=1` 只打印命令，
额外参数追加给 `tensorfold-native serve`（如 `./start.sh restart --context 131072`）。

`prepare.sh` 构建镜像 `tensorfold-qwen38:v1.3.8-fb00ac3`：TensorFold v1.3.8 + 全部 `patches/`，Zig 0.17.0，
libjpeg-turbo / libwebp 解码器、FFmpeg 9.0.2 + `libtfvideo.so`、`libpdfium.so`，基于 `nvcr.io/nvidia/pytorch:26.07-py3`，
构建步骤 `fatbins native video grammar`；`libtfgrammar.so` 由镜像从 TensorFold 的 shim + 钉扎的 xgrammar v0.2.8 自行编译
（这样 `patches/` 才能改到 shim，`0017` 靠它生效）。随后下载并校验 checkpoint（`qwen4_exp` ModelOpt NVFP4，21 个 shard）。

`scripts/harden.sh`（可选）把用不到的 NGC 组件剪成单独一层，打 `tensorfold-qwen38:<tag>-hardened-<hash>` 标签，不动 `$IMAGE`；
用 `IMAGE=<该 tag> ./start.sh restart` 才会用它。两个开关默认关：`APT_UPGRADE=1`、`PIP_UPGRADE="urllib3==2.8.0 pillow==13.0.0"`。
**没有运行任何扫描器，也不承诺 CVE 数字**；它保证的是启动闸门（`--help` 可跑、解码器在位、下载所需的 Python 包与 `hf` CLI 还在），
失败就删掉该标签。注意：**镜像不会变小**——被清掉的文件以 whiteout 留在后一层。

## KV 与内存

单 token 的缓存：bf16 30,784 字节（满窗 7.52 GiB）、fp8 17,888 字节（4.37 GiB）。默认 checkpoint 下可用池约 **27–29 GiB**
（约 140–160 万 fp8 token）= 加载后的 `MemAvailable` 减 9 GiB reserve，`VISION=1` 再减 2 GiB 工作区。每个流启动时拿一个完整窗口
（4.78 GiB），放不下的 `PARALLEL` 直接拒绝；余下的是 prompt cache（约 3.4–5.1 GiB，是上限不是预留）。**262,144 是本构建上限**，
引擎没有 YaRN，`start.sh` 会拦住更大的设置。耗尽统一内存会卡死机器，满载也请留 9 GiB。

## 思考与采样

- 默认先思考；`chat_template_kwargs.enable_thinking=false` 关闭，`reasoning_effort` 取 `low` / `medium` / `xhigh`。思考在
  `reasoning_content`，正文在 `content`。
- 思考吃光 `max_tokens` 时正文为空：用 `thinking_budget`（请求字段或 `--thinking-budget N`）在指定 token 后强制收口。
- 不给 `seed` 的采样请求每次换种子；要可复现就传 `seed` 或用 `--prompt-seed` 启动。
- 非零 `presence_penalty` / `frequency_penalty` 被 HTTP 400 拒绝（v1.2.7 起），用 `top_p`/`top_k`/`min_p` 控制重复。
- 思考中若写出 `<|endoftext|>` / `<|im_end|>` 等控制 token，回复会直接停在该处（`content` 为空），客户端可当作失败轮重试。
- **`tool_choice: "required"` / 具名函数 / 结构化输出**由 `libtfgrammar.so` 强制；`TENSORFOLD_GRAMMAR_COMPILE_MS`（本仓库 30 s）
  决定 schema 编译能等多久。关思考时 grammar 从第一个 token 就强制调用，工具多时挑选可能不如 `auto` 相关，建议保持思考开。

## API 要点

- 端点：`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`（Anthropic）、`/v1/models`、`/tokenize`、
  `/detokenize`、`/health`、Prometheus `/metrics`。
- HTTP 400：`logprobs`/`top_logprobs`、`n≠1`、非零 presence/frequency penalty、超窗请求。
- KV 池满时**拒绝而非排队**；准入按 prompt + `max_tokens` 预留，并先释放 kept 状态。prompt+`max_tokens` 恰好等于 `--context`
  的请求会被准入（`tools/context_boundary.py` 覆盖）。
- **流式心跳**：补丁 `0016` 让 `--sse-keepalive`（15 s）在「距上次真正写给客户端」超时后发出。**经 LiteLLM 等会重组 SSE 的
  代理时注释行被丢弃**，此时心跳传不到最终客户端，需要在代理侧另加。

## 补丁清单

`patches/*.patch` 是对 TensorFold v1.3.8（`fb00ac31`）的改动，按序 `git apply`：

| 补丁 | 作用 |
| --- | --- |
| `0002` | 图像预算 16,384 token（量化视觉塔加载上游 v1.3.3 起自做） |
| `0003` | Flash Next 的 fp8 KV：五个满窗放进 bf16 只够三个的空间；含 fp8 attention reader 与 MTP 头缓存策略 |
| `0004` | prompt 的 MXFP8 投影走 128×128 tile（scale 折进权重），prefill +7–9%，`PROMPT_MX128=0` 关 |
| `0005` | CUDA 引擎的视频 part（采样与 patchifier 是上游代码；解码需 `VIDEO=1`） |
| `0006` | prompt pass 的 hyper-connection 上投影在 epilogue 混行、共享专家 down 直写 slot（同 bit） |
| `0007` | verify pass 的 `lm_head` 分两段精确计算（同 bit，配合上游批量 `drawsMany`） |
| `0008` | 可选 W4A4：prompt 的路由 MoE `gate_up` 走 FP4 mma（改变数值，默认关） |
| `0009` | prompt attention 直接 stage fp8 KV code、寄存器内扩宽，attention 约快 25%（同 bit） |
| `0010` | 可选：QSA indexer 打分走 bf16 tensor core（约 3×，改变 top-512 并列，默认关） |
| `0011` | 可选：DeltaNet 递推按 WY 形式分块（非逐 bit，默认关） |
| `0012` | 下一 chunk 的 n-gram 文件 hint 走辅助线程，省 120–160 ms 宿主空档（同 bit） |
| `0013` | 可选：MoE slot 用 bf16，减半 down 写 / write-back 读的字节（改变数值，默认关） |
| `0014` | strided MXFP8 prompt tile + 共享专家 gate+up 的分组 `qmmf` decode 启动 |
| `0015` | BF16 scale-folded NVFP4 prompt 专家 K32 tile、Blackwell PDL、严格环境开关注册 |
| **`0016`** | **SSE 心跳改按「流最后一次真正写入」计时并每 pass 检查，扣住的工具调用期间不再静默；回复不变** |
| **`0017`** | **`TENSORFOLD_GRAMMAR_COMPILE_MS`：grammar 编译等待上限可配（本仓库 30 s），并由镜像源码编译 `libtfgrammar`** |

上游自 v1.2.7 起已自带 v1.1.4 系列的大部分能力（`SEMPLED_HEADS`、`KEEP_LATE`、`SHARED_SIDE`、`GDN_LANES`、`CONFIDENCE`
等，本配方在 `config.sh` 里设好）；`TF_FLASHNEXT_SHARED_DRAFTS` 已由 v1.3.7 的 `#5265` 变成默认行为而移除。
来源与归属见 [`CREDITS.md`](CREDITS.md)，逐版本改动与实测见 [`CHANGELOG.md`](CHANGELOG.md)。

## 检查工具

| 脚本 | 作用 |
| --- | --- |
| `tools/exact.py` | 贪婪回复：drafted / `"draft": false` / 并发必须一致（`--pad 3000` 测长 prompt） |
| `tools/toolcheck.py` | 工具调用的数组参数必须回来成 JSON 数组 |
| `tools/needle.py` | ~200k token prompt 里的暗号 |
| `tools/prompt_reuse.py` | 续算 prompt 与全新一致 |
| `tools/bench_streams.py` / `bench.py` | 1–5 并发 decode 与 4k–128k prefill |
| `tools/context_boundary.py` | 恰好填满窗口成功、多一 token 被拒 |
| `tools/visioncheck.py` | 图像输入（红圆 + 蓝方） |
| `tools/test_*.py` | 离线测试（README 声明、harden、INT4 拒服、PDF/视频输入等） |

## 仓库结构

```
start.sh / stop.sh   启停
scripts/             prepare.sh, config.sh, harden.sh, publish-image.sh, ablit_view.py
patches/             对 TensorFold v1.3.8 的改动（0002–0017）
tools/               检查脚本
docs/                额外文档（含性能历史基线）
README.md            本文件（中文，默认）· README.en.md 英文版
CREDITS.md / CHANGELOG.md / NOTICE
```

## 许可与致谢

MIT（见 [`LICENSE`](LICENSE)）；模型权重遵循 checkpoint 自身许可（默认 NVIDIA Open Model Agreement，基座为 Qwen Community
License 1.0）。镜像基于 NVIDIA PyTorch 容器再分发，其中的 NVIDIA 软件受其许可约束。

引擎是 Ash Hart（[ashhart](https://github.com/ashhart)）与 TensorFold 贡献者的
[TensorFold](https://github.com/ashhart/TensorFold)；`patches/0002`–`0013` 由 MiaAI-Lab 编写，`0014`–`0015` 来自上游 PR #94，
`0016`/`0017` 与本 fork 的部署改动由 [eug3](https://github.com/eug3) 完成，`0005` 来自 chai-md。模型为 Qwen 团队出品，
默认 checkpoint 为 NVIDIA 的 FP4 QAD 导出；grammar 运行时是 xgrammar。完整清单见 [`CREDITS.md`](CREDITS.md)。

## 回滚

两台机器都保留 v1.2.7 镜像 `tensorfold-qwen38:v1.2.7-93a2e93`：

```bash
git checkout 4238157 && ./start.sh     # 约 60 s 回到 v1.2.7
```

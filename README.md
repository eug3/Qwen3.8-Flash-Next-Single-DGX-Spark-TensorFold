<h1 align="center">单台 DGX Spark 上的 Qwen3.8 Flash Next（TensorFold）</h1>

<p align="center">
  <sub>上游配方由 <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a> 维护 · 本仓库是其 fork，用于内网两台 Spark 的部署</sub>
</p>

> **语言：** 本文是**默认**的中文版。英文版见 [`README.en.md`](README.en.md)。两份内容与发布号一致，改动会同步。
>
> **本 fork 的差异：** 建立在 TensorFold **v1.3.8**（`fb00ac31`）之上，补丁 `0002`–`0017`。相比上游多了三个补丁：
> `0016`（流被扣住期间的心跳）、`0017`（grammar 编译上限可配 + `libtfgrammar` 改为源码编译）；另外采用上游 PR #94 的
> v1.3.8 移植与 Spark 优化栈（`0014`/`0015`）。当前在两台 DGX Spark（138 / 139）上以 `PARALLEL=4` 提供服务。

> **默认模型：NVIDIA 量化感知蒸馏（QAD）的 FP4 checkpoint，接近 bf16。** 默认服务
> [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)：NVIDIA 以 bf16 模型为教师训练
> NVFP4 与 MXFP8 权重，因此 4 bit 权重是针对 bf16 调过的。按其模型卡（非本仓库实测）：GPQA Diamond 91.5%、ToolEvalBench 88.7%，
> bf16 为 92.2% 与 89.4%。`./start.sh` 服务的就是它。

通过 OpenAI 兼容接口，在**单台** NVIDIA DGX Spark（GB10，128 GB 统一内存）上服务 **Qwen3.8 Flash Next**。引擎是
[TensorFold](https://github.com/ashhart/TensorFold) 的 Zig 实现 `tensorfold-native`（release
[v1.3.8](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8)，commit `fb00ac31`，叠加本仓库的 `patches/`），跑在 NVIDIA 的
PyTorch 容器里。单 GPU；图像输入默认开启（`VISION=1`），视频需显式开启（`VIDEO=1`）。`VISION=0` 只服务文本。

默认 checkpoint 的量化构成：路由专家 NVFP4（group size 16，CSF 压缩的 scale），attention 与共享专家线性层 MXFP8，MTP 专家与
视觉塔也量化（视觉塔 MXFP8 attention、W4A16 NVFP4 MLP），n-gram 表 FP8，512 个路由专家、每 token 取 10 个。
（INT4-AutoRound checkpoint 由 `main` 上的 db281878 配方服务，本分支不支持：Flash Next CUDA 引擎没有 INT4 路径。）

- **Checkpoint（默认）**：[`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)，
  revision `b9ce18a6887e18c089fdea8509a33e63429a3300`（约 96 GiB；开着视觉加载约占 81 GiB 内存，实测）。
- **API 模型名**：`Qwen3.8-Flash-Next`
- **上下文**：单请求 **262,144 token**（原生窗口，本引擎没有 YaRN 扩展）。并发数由 `PARALLEL` 决定（配方默认 5，本仓库部署用 4）。
  一个满 262,144 窗口的流在 fp8 KV 下占 4.78 GiB；放不下的 `PARALLEL` 会在启动时被拒。
- **一条命令**：`./start.sh` 首次运行会准备环境并启动，`./stop.sh` 停止。

## 性能

> 下面分三层：**当前构建的实测**（本仓库两台机器，`tools/bench_streams.py`）→ 上游 PR #94 在 `PARALLEL=5` 下的实测 →
> **v1.1.4 构建的 sparkDash 历史基线**。sparkDash 尚未在 v1.3.8 上重跑，所以那张大表仍是 v1.1.4 的；新构建的数字以
> `bench_streams.py` 为准，两者**不可直接比较**（prompt 更短，且 code 行没有关思考，见下）。

### 本仓库两台机器的实测（2026-12-03）

同一台机器（138）、同一天、`tools/bench_streams.py`，greedy，`VISION=1`、`CONTEXT=262144`、`PARALLEL=4`、fp8 KV：

| 项目 | v1.2.7 + 13 补丁 | **v1.3.8 + 16 补丁** | 变化 |
| --- | ---: | ---: | ---: |
| decode prose 1 / 2 / 4 路（合计 tok/s） | 61.1 / 116.0 / 202.3 | **61.2 / 119.1 / 214.2** | +0% / +3% / +6% |
| decode code 1 / 2 / 4 路（合计 tok/s） | 53.4 / 99.4 / 177.8 | **52.6 / 101.2 / 185.0** | −2% / +2% / +4% |
| prefill 4.0k / 9.5k / 31.5k token（tok/s） | 2,434 / 2,483 / 2,431 | **2,621 / 2,795 / 2,837** | +8% / +13% / +17% |
| 31.5k prompt 首 token | 12.94 s | **11.08 s** | 快 1.9 s |

139（另一台 Spark）在新构建上：prose 59.3 / 215.0 tok/s、code 50.3 / 185.6 tok/s（1 / 4 路），prefill 2,589 / 2,881 tok/s
（4.0k / 31.5k），与 138 一致。

**Sense 类负载**（采样 `temperature=1.0`、`top_p=0.95`、`top_k=20`，思考 high，强制具名工具调用，`parallel_tool_calls: false`，
带 JSON schema 语法掩码）：同一时刻在两台机器上跑同一份 prompt，合计吞吐为
**63.6 / 101.8 / 129.9 / 152.9 tok/s**（1/2/3/4 路），对照 v1.2.7 的 70.9 / 106.7 / 133.4 / 155.6（−1.7% ~ −10.4%）；
按「完成 token ÷ 整个请求墙钟」算的单请求有效速率是 33.5/26.9/23.4/20.3 对 35.6/27.9/23.1/20.2，差距在 1–6%，属跨机噪声范围。

> **口径提醒：** 采样请求的速率必须按整个请求的墙钟算，不能只看「首个数据事件到最后一个数据事件」。强制工具调用被
> `parallel_tool_calls: false` 扣住时，流的尾部是静默的；v1.2.7 的静默尾更长，用它量会把旧版算高、新版算低。
> 本仓库早期一份「慢 3–8 倍」的结论就是混用了不同时间、不同 prose 的线上日志并用了这个错误除数，不可复现，已作废。

### 上游 v1.3.8（PR #94 实测，`PARALLEL=5`）

v1.3.8 + 补丁 `0002`–`0015`、当前默认开关（2026-12-02，`tools/bench_streams.py`，`VISION=1`、`CONTEXT=262144`、fp8 KV）：
prose **62.2 / 172.5 / 253.9 tok/s**、code **53.4 / 148.1 / 224.8 tok/s**（1 / 3 / 5 路）；
prefill **2,750 / 2,906 / 2,699 tok/s**（4k / 31k / 126k，16k 处峰值 **2,947**）；199,730 token needle 的 prefill **81.02 s**。

### v1.1.4 构建的 sparkDash 表格（历史基线）

> 这张表是 2026-10-27 在 v1.1.4 上测的，保留作为下面「逐版本对比」的参照。sparkDash 没有在 v1.3.8 上重跑；
> 当前构建的数字是上面的 `bench_streams.py`。表里引用的 A/B 是 v1.2.7 配 `0001`–`0004`。

默认 checkpoint、`./start.sh` 默认设置（262,144 窗口、5 并发、fp8 KV、视觉开、MTP drafts、TensorFold v1.1.4 + 补丁 `0001`–`0017`）。
单台 DGX Spark（GB10），用 [sparkDash](https://github.com/MiaAI-Lab/sparkDash) 的 Decode / Prefill 基准在同一台机器上测得（无网络往返）。
prose：temperature 0.7，思考开；code：temperature 0，思考关。合计为各请求解码速度之和，TTFT 为首 token 时间。

**Decode，prose**

| 并发 | 合计 | 单请求 | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 55.6 tok/s | 55.6 tok/s | 136 ms |
| 2 | 95.4 tok/s | 49.4 tok/s | 234 ms |
| 4 | 145.1 tok/s | 38.1 tok/s | 300 ms |
| 5 | 156.1 tok/s | 35.0 tok/s | 370 ms |

**Decode，code**

| 并发 | 合计 | 单请求 | TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 110.5 tok/s | 110.5 tok/s | 164 ms |
| 2 | 147.2 tok/s | 78.7 tok/s | 212 ms |
| 4 | 192.9 tok/s | 52.7 tok/s | 374 ms |
| 5 | 217.6 tok/s | 48.0 tok/s | 403 ms |

**Prefill**（冷 prompt，无缓存命中）

| Prompt token | Prefill | TTFT |
| ---: | ---: | ---: |
| 4,134 | 3,050 tok/s | 1.52 s |
| 8,231 | 2,956 tok/s | 2.95 s |
| 16,421 | 2,839 tok/s | 5.95 s |
| 32,807 | 2,735 tok/s | 12.16 s |
| 65,574 | 2,230 tok/s | 29.57 s |
| 131,110 | 2,269 tok/s | 57.94 s |

**怎么读 decode 数字**：sparkDash 的 `DecodeBench` 让每个请求流式返回，速率 = `(completion_tokens − 1) / (最后一个流式 token 的时刻 − 第一个的时刻)`，
TTFT 不计入。MTP drafts 只有在被接受时才有收益，所以 decode 速度**依赖文本**：一个要求写注释和 docstring 的 code 请求、
或换一个 prose prompt，速度就不同；跨 harness 的数字只有在 prompt、采样、思考设置都一致时才可比。
`tools/bench_streams.py` 用的是自己更短的 prompt 且不关 code 的思考，因此它的 code 行不能与上表直接比较
（[#85](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/85)、
[#86](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/86)）。

单流 prose 在早期多次测量中波动 46–55 tok/s（同样设置下四次为 46.2、46.9、48.5、55.0，约 15%），因此把单点差异读成
「提升」要谨慎。另外，**跨机器测速会把链路往返算进 TTFT**，请在 Spark 本机跑基准。

### 检查

v1.3.8 + `0002`–`0017`（2026-12-03，两台 Spark，`./start.sh` 默认 + `PARALLEL=4`，fp8 KV，`VIDEO=0`）全部通过：

- `tools/exact.py`：6 条 drafted 回复（538 drafts accepted）与 `"draft": false` 的结果逐字节相同；6 条并发与逐条相同
- `tools/exact.py --pad 3000`：同上（555 drafts accepted）
- `tools/toolcheck.py` 3/3、`tools/visioncheck.py` OK
- `tools/prompt_reuse.py 30000`：冷 31,557 token 12.2 s（138）/ 各后续轮 99.3% 复用、0.35 s
- `tools/context_boundary.py --context 262144`：16 项检查通过
- `tools/needle.py` 200k：找到（prefill 83.5 s）
- 启动窗口自检 1,176/1,176（宽度 1–48）；加载 73 s（138）/ 70 s（139）

上游 PR #94 在其 `PARALLEL=5` 环境下的完整检查（`zig build test-cuda-host`、`compile-cuda-tests`、`check-native-cuda-host`、
`prepare.sh`、`harden.sh` 启动闸门、`exact`、`--pad 3000`、`toolcheck`、`visioncheck`、`prompt_reuse`、200k needle、
`context_boundary`）记录在其 PR 说明与 CHANGELOG 中。

#### 逐版本历史记录（对比数据）

新构建与旧构建的对比都按「同机、同日、同参数」取，避免跨机器与跨文本带来的假差异；完整记录见
[`CHANGELOG.md`](CHANGELOG.md)。

| 构建 | 补丁 | 当时的对比结论 |
| --- | --- | --- |
| **v1.3.8** | `0002`–`0017` | 对比 v1.2.7（同机同日）：prefill **+8% / +13% / +17%**（4k / 9.5k / 31.5k），31.5k 首 token 12.94 s → **11.08 s**；decode prose +0 / +3 / +6%、code −2 / +2 / +4%（1 / 2 / 4 路）；Sense 类采样负载持平（合计 −1.7% ~ −10.4%，单请求 1–6%） |
| v1.3.8（PR #94） | `0002`–`0015` | `PARALLEL=5`：prose 62.2 / 172.5 / 253.9、code 53.4 / 148.1 / 224.8 tok/s（1 / 3 / 5 路），prefill 2,750 / 2,906 / 2,699 tok/s（4k / 31k / 126k） |
| v1.3.6 | `0002`–`0005` | 与 v1.3.5 相比 decode 差 ±0.5%、prefill 快 0–0.9%；十个新服务器上 `exact.py` 输出逐字节相同 |
| v1.3.5 | `0002`–`0005` | 与 v1.3.4 相比 decode ±0.5%、prefill 快 0–0.9%；`WINDOW_CHECK` 让单流重复长文本解码约快 25% |
| v1.3.4 | `0002`–`0005` | 与 v1.3.2 相比 decode/prefill 都在 0.5% 内；`GATHER_EARLY` 让新服务器上 5 流采样 decode +4.7% |
| v1.3.2 | `0001`–`0005` | 与 v1.3.0 相比 decode ±0.5%，fused read-out（`READOUT_FUSED`）给 prefill 约 +4%；200k needle 92.7 s（v1.3.0 为 95.6 s） |
| v1.2.7 | `0001`–`0004` | 与更早的 v1.1.4 相比：decode 1 / 3 / 5 路 +1% / +17% / +37%（prose）、prefill −9% / −16% / −15%；补丁 `0004` 把 prefill 拉回 2,303 / 2,443 / 2,293 tok/s |
| v1.1.4 | `0001`–`0017` | sparkDash 表格即此版本的实测（见[性能](#性能)），也是上面各版本对比的基准 |

## 环境要求

- 一台 DGX Spark（或其他 128 GB 统一内存的 GB10 机器），GPU 上没有别的大负载。默认窗口在启动时需要约 **107 GiB** 的
  `MemAvailable`（加载约占 81 GiB）：权重、一份满缓存、scratch 余量和保留下限。低于该值 `start.sh` 会拒绝启动（`MEM_NEED_GIB`）。
- Docker + NVIDIA container runtime，当前用户在 `docker` 组内。
- 全新机器约需 **160 GB** 空闲磁盘：checkpoint 约 96 GiB 在 `~/.cache/huggingface`，镜像在 Docker root 下。
  `scripts/prepare.sh` 会检查这两处；建议至少留 100 GB。
- 可选：宿主机装 `hf` CLI，并把 Hugging Face token 放在 `~/.cache/huggingface/token` 或 `HF_TOKEN`。checkpoint 是公开的；
  `ABLIT=1` 需要 token（overlay 是 gated 的）。

## 快速开始

```bash
git clone https://github.com/eug3/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
./start.sh
```

首次运行会构建引擎（TensorFold v1.3.8 + `patches/`，kernel 编译进二进制）并在缓存里没有 checkpoint 时下载它；后续启动直接加载权重。
`start.sh` 会逐步打印、跑一次冒烟测试、输出 `Qwen3.8-Flash-Next is now LIVE! on port 8888` 后返回 shell。

```bash
curl -s http://<spark-ip>:8888/v1/models

curl -s http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next",
  "messages": [{"role": "user", "content": "写一个 Python 斐波那契函数。"}],
  "max_tokens": 1000
}'
```

任何 OpenAI 客户端都可用：`base_url = "http://<spark-ip>:8888/v1"`，模型名 `Qwen3.8-Flash-Next`。支持流式、工具调用与
reasoning 内容。模型会先思考再回答，`max_tokens` 要给够。请求里加 `"draft": false` 即逐 token 直出，可作为核对基准。

```bash
./start.sh restart
./stop.sh
docker logs -f qwen38-flash-next-tf
curl -s http://<spark-ip>:8888/health
```

## 选择 checkpoint

`./start.sh` 默认服务 NVIDIA 的 FP4 QAD checkpoint（`CHECKPOINT=nvfp4`）。INT4-AutoRound（`CHECKPOINT=int4`）**本分支不支持**：
Flash Next CUDA 引擎没有 INT4 路径，`main` 上的 db281878 配方仍然可以。

用 `docker inspect -f '{{.Config.Cmd}}' qwen38-flash-next-tf` 看当前跑的是哪个 checkpoint（`serve` 后面的路径即它）。
`DRY_RUN=1 ./start.sh` 只打印将要执行的动作（模型、所需内存、docker 命令），不启停任何东西。要服务同格式的其他模型目录，
设 `MODEL_ID`（以及 `MODEL_REVISION`，留空表示最新）而不用 `CHECKPOINT`；手设的 `MODEL_ID` 不带预设 revision 钉扎。

## ABLIT（可选）

`ABLIT=1` 服务 NVIDIA FP4 checkpoint 并嫁接 [drowzeys 的 Keys「house-qsa」去拒答 overlay](https://huggingface.co/drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47)。
overlay 替换 24 个张量：12 个 attention（QSA）层的 `self_attn.o_proj`（权重与 scale，MXFP8），按 rank-1 拒答方向投影后重新量化。
DeltaNet 的 `out_proj`、所有专家、MTP head、n-gram 表、视觉塔与 chat template 仍是 NVIDIA 的（见 overlay 的 `ABLIT_META.json`）。
该模型去掉了安全拒答；使用前请阅读其 Responsible Use Agreement。

overlay 是 gated、免费、自动批准的：登录状态下在其 Hugging Face 页面接受条款，然后 `export HF_TOKEN=hf_...` 或 `hf auth login`，再：

```bash
ABLIT=1 ./start.sh restart
```

`ABLIT=0`（默认）回到原始 checkpoint。首次 `ABLIT=1` 启动会下载约 190 MB 的 sidecar；checkpoint 本身不重新下载也不修改。
被替换的张量 dtype 与 shape 与原张量相同，所以启动所需内存不变；速度尚未测。

实现方式：`scripts/prepare.sh` 调用 [`scripts/ablit_view.py`](scripts/ablit_view.py)，构造目录
`$HF_CACHE/tensorfold-qwen38/ablit-b9ce18a6-c44f5b92`，里面是指向原始 snapshot 每个文件的符号链接、作为
`tensors/house-qsa-oproj-mxfp8-L3-47.safetensors` 的 sidecar，以及一个把 24 个张量名指向它的 `model.safetensors.index.json`。
TensorFold 引擎按索引文件给出的路径顺序读取 shard，并从第一个含该张量的 shard 取值；sidecar 的路径排在
原始 `tensors/model-*` 之前。脚本会在 sidecar 名称不是恰好那 24 个、某个原始张量 dtype/shape 不符、或 sidecar 无法排在前面时
拒绝构建。仅适用于固定 revision 的 `CHECKPOINT=nvfp4`。用 `docker inspect` 检查 `serve` 后面的路径是否以 `ablit-b9ce18a6-c44f5b92` 结尾。

**已验证的部分**：目录构建器对真实 sidecar 与真实 index/shard 头（24/24 名称、dtype 与 shape 一致）通过，离线测试
`tools/test_ablit_view.py` 通过；`ABLIT=1` 能启动并响应 `/health`。**尚未**在其上跑 `tools/exact.py`、`tools/needle.py` 与拒答检查。
overlay 作者自己的数字（thinking-off 下 refusal32 32/32）是他们的，不是本仓库实测。因为改的是权重，回复必然与原始 checkpoint 不同；
本仓库那些「逐字节相同」的检查比较的是同一构建自身，不是 `ABLIT=1` 与 `ABLIT=0` 之间。

## 图像与视频

模型自带的视觉塔（27 层、0.84 GiB，来自同一个 checkpoint）把图像变成 token。引擎自己解码图像（JPEG 用 libjpeg-turbo，WebP 用
libwebp 解码器，都编进镜像）并在 GPU 上跑视觉塔。按 OpenAI 的 content part 形式放在 user 消息里：

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}},
    {"type": "text", "text": "这张图里有什么？"}]}],
  "max_tokens": 2000
}'
```

- **格式**：JPEG、PNG、WebP。
- **单请求上限**：最多 50 张图（一个会话的所有轮次累计），单张 10 MB，合计 64 MB。
- **token 预算**：所有图共用最多 16,384 行，单张最多 4,096（`"detail": "low"` 时单张 256）。

**视频需显式开启（`VIDEO=1 ./start.sh restart`）**：引擎按 2 帧/秒采样，每两帧一组，每组消耗的 token 与一张图相当。解码在服务端
通过 `libtfvideo.so` 完成——TensorFold 自己的 `tf_video.c` 加一个静态 FFmpeg 9.0.2（`scripts/prepare.sh` 从它钉扎 SHA-256 的
tarball 构建，只启用 H.264、HEVC、VP8、VP9、MPEG-4 解码器与 MP4/MOV、Matroska/WebM 解复用器，并带 `--disable-network`、
`--disable-programs`）。镜像把该库放在 `/opt/tensorfold/libexec/tfvideo`，不在服务器探测的任何路径上，所以默认 `VIDEO=0` 时
`video_url` 被拒、也没有任何东西链接 FFmpeg；`VIDEO=1` 才把该目录加进 loader 路径并传 `--vision-video-tokens`。需要 `VISION=1`：

```bash
VID=$(base64 -w0 clip.mp4)
curl -s http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next",
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,'"$VID"'"}},
    {"type": "text", "text": "这段视频里发生了什么？"}]}],
  "max_tokens": 2000
}'
```

- **单请求上限**：最多 `MAX_VIDEOS`（4）段视频，共用 `TENSORFOLD_VIDEO_TOKENS`（16,384 行），单段最多 256 帧；帧组与图像共用
  50 组、16,384 行的预算，全默认时一个请求大约可放 50 秒素材（含其中图像）。
- **来源**：[chai-md](https://github.com/chai-md) 的补丁
  [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90)，由 MiaAI-Lab 移植到 v1.2.7 并带到
  v1.3.8，即 `patches/0005`；服务端部分（`--vision-max-videos`、`--vision-video-tokens`、video part、`core/qwen_vl/video.zig` 采样器）
  是 TensorFold 的，与 Triton 宿主走同一条路径。
- **尚未在 Spark 上实测**：补丁可编译（`zig build check-native-cuda-host`），`zig build video` 能产出库，但没有真实视频请求被服务过，
  `tools/visioncheck.py` 只覆盖图像。

**PDF 文档需显式开启（`PDF=1 ./start.sh restart`）**：服务器接受 `--vision-pdf`，并读取 Anthropic 的 `{"type": "document"}`、
OpenAI 的 `file` / `input_file`，以及带 `data:application/pdf;base64,` 的 `image_url`。引擎用自带 PDFium
（`libpdfium.so`，来自镜像里钉扎的 pypdfium2 wheel）逐页渲染成图像，然后按图像 prompt 继续。上游限额：单文档 32 MiB、16 页
（`TENSORFOLD_MAX_PDF_PAGES` 可调小），页面与图像共用预算；渲染在每文档启动、到时限即杀的 `tensorfold-native --pdf-render-worker`
子进程里跑，字节先检查再解析。只支持内联数据：`document.source.url` 被拒而不抓取，`VISION_URLS` 不改变这一点。未开 `PDF=1` 时
这些 part 会以 `PDF inputs are off on this server; start the server with --vision --vision-pdf` 被拒。

默认只接受 data URL；`VISION_URLS=1` 额外允许服务器抓取公网 `https://` URL。图像 prompt 会保留用于前缀复用（按字节哈希匹配，
TensorFold 自 v1.1.4 起内置），所以带图会话的下一轮只 prefill 新增行，但每轮视觉塔仍会为每张图跑一次。请求体最大 96 MiB。
`VISION=0 ./start.sh restart` 只服务文本，并把 2 GiB 视觉工作区还给 KV 池。

**实测（Zig 引擎，TP=1，`--vision`，预热三次）**：单图（1,217 token）首 token 1.0 s；10 图（3,035 token）2.3 s。新尺寸首次使用更慢
（5,107 token 的图用了 35 s）。视觉塔稳定占 0.84 GiB，峰值约 1–1.7 GiB。开视觉的文本回复与纯文本引擎一致。

## `start.sh` 与 `scripts/prepare.sh` 做了什么

1. **准备**：镜像或 checkpoint 与当前设置不符时运行 `scripts/prepare.sh`。
2. **检查**：参数（用 `tensorfold-native` 自己的解析器在一次性容器里校验）、端口、可用内存。参数打错不会动正在跑的服务；
   `./start.sh restart` 也是检查全过之后才停旧服务。
3. **启动**：`tensorfold-native serve`，设置来自 `scripts/config.sh`。
4. **加载**：打印日志；`MemAvailable` 低于 `MEM_FLOOR_GIB`（9 GiB）就中止。
5. **冒烟测试**，然后打印 LIVE。

`FOREGROUND=1 ./start.sh` 保持前台并返回容器退出码；额外参数会追加到 `tensorfold-native serve` 的默认参数之后
（例如 `./start.sh restart --context 131072`）。`DRY_RUN=1 ./start.sh` 只打印 docker 命令，不做任何改动。

**`scripts/prepare.sh`**：

1. 预检：Docker、磁盘。
2. 构建镜像 `tensorfold-qwen38:v1.3.8-fb00ac3`：TensorFold v1.3.8（`TF_REF`）+ 全部 `patches/*.patch`，Zig 0.17.0，
   libjpeg-turbo 与 libwebp 解码器（从校验过 SHA-256 的源码构建），FFmpeg 9.0.2 与 `libtfvideo.so`（`zig build video`，放在服务器
   不探测的路径），以及 wheel 里的 `libpdfium.so`，基于 `nvcr.io/nvidia/pytorch:26.07-py3`；构建步骤是
   `fatbins native video grammar`。**`libtfgrammar.so` 由镜像自己编译**：TensorFold 的 shim + 它钉扎的 xgrammar v0.2.8
   （commit 在 `scripts/config.sh` 里校验，checkout 走 gh-proxy），这样 `patches/` 也能改到 shim——这正是补丁 `0017` 生效的前提。
   会先尝试拉取匹配的预构建镜像（`PULL=0` 强制本地构建）；v1.3.8 补丁集尚未发布镜像，首次会构建。
3. 下载 checkpoint（钉扎 revision）。
4. 校验它是 `qwen4_exp` ModelOpt NVFP4 checkpoint 且每个 shard 都在。
5. 仅 `ABLIT=1` 时：拉取 overlay sidecar 并嫁接进 checkpoint 目录。

```bash
scripts/prepare.sh
scripts/prepare.sh --rebuild
PREPARE=1 ./start.sh restart
```

### 镜像加固（可选）

`scripts/harden.sh` 把本配方用不到的 NGC 基础镜像部分剪掉，作为单独一层：`linux-libc-dev`（容器共享宿主内核）、Nsight 探查器、
Debian 的 `python3-pip`/`python3-setuptools` 及其内置 `urllib3`/`msgpack` 副本，然后重装 `python3-yaml`（否则会被
`apt-get autoremove` 删掉，而容器内下载 checkpoint 需要它）。它**不会**改 `$IMAGE`：而是在旁边打一个
`tensorfold-qwen38:<tag>-hardened-<hash>` 标签，用 `IMAGE=... ./start.sh restart` 指定它服务。`prepare.sh` 与 `start.sh` 都不会调用它。

两个可选开关，默认关（都用可复现性换 CVE 计数）：`APT_UPGRADE=1`（跑一次 `apt-get upgrade`）、
`PIP_UPGRADE="urllib3==2.8.0 pillow==13.0.0"`（按名字升级，不点名就不动）。脚本不承诺任何 CVE 数字，只承诺一个可信闸门：
新标签只有在 `tensorfold-native --help`、`serve --help` 仍可运行、解码器仍在引擎查找的位置、下载路径需要的
`yaml, requests, filelock, fsspec, packaging, huggingface_hub` 与 `hf` CLI 都还在时才保留，否则删掉标签、不动 `$IMAGE`。

一个预期要先说清：**镜像不会变小**。被清掉的文件以 whiteout 形式写进后一层，基础层的字节仍在；变的是服务器（以及扫描合并 rootfs
的扫描器）看到的文件系统。

## KV 与内存

KV 默认 FP8（`KV_DTYPE=fp8`），有损：与 bf16 缓存约 98.8% top-1 一致，所以自由生成的回复可能与 bf16 不同。`KV_DTYPE=bf16` 是精确缓存。
FP8 可与图像输入同时使用。该格式改编自 MiaAI-Lab GLM 配方的补丁 `0038-glm-kv-fp8`。

TP=1、13 层（12 attention + MTP head）下单 token 的缓存：

| 类型 | 每 token 字节 | 一条 262,144 token 序列 |
| --- | ---: | ---: |
| bf16 | 30,784 | 7.52 GiB |
| fp8 | 17,888 | 4.37 GiB |

FP8 把 key 连通 scale 一起存，value 存为 code；indexer key（256 字节）与 pooled block（64 字节）仍是 bf16。

**默认 checkpoint 下可用 KV 总量约 27–29 GiB，约 140–160 万 fp8 token。** 这是引擎启动时报告的池（日志里的
`N streams at once, 4.78 GiB each ... of 29.0 GiB left after a 9.0 GiB reserve`）。池 = 权重加载后的 `MemAvailable`
减去 `TENSORFOLD_MEMORY_RESERVE_GIB`（9 GiB），`VISION=1` 时再减 2 GiB 视觉工作区。它跟随启动时的空闲内存变化
（机器上其他容器会压缩它）。权重加载约占 81 GiB（26.8 GiB 的 NVFP4 n-gram 表由宿主经 page cache 从磁盘读，不驻留 GPU）。

**每个流在启动时拿到完整窗口。** 5 个窗口占 23.9 GiB，池的其余部分是 prompt cache（约 3.4–5.1 GiB）。放不下的 `PARALLEL`
会在启动时被拒（例如 262,144 token 下 `PARALLEL=8` 需要 38.27 GiB）。池内的准入规则是 prompt + `max_tokens` 能放下就接，
放不下就拒，不排队。

**prompt cache 是上限而非预留。** CUDA 上它最多只能拿权重与流之外的余量，所以 `--prompt-cache-gib` 只能调低不能调高；
5 流时改它没有效果，只有余量更大（更小的 `PARALLEL` 或 `--context`）时才有意义。`--prompt-cache-over-cap` 在 CUDA 上被拒。
为长多轮 prompt 加大缓存要以流数或窗口为代价：`PARALLEL=4` 比 5 流多出一个窗口的 4.78 GiB 给缓存。

我们试过 `PARALLEL=6` + `TENSORFOLD_MEMORY_RESERVE_GIB=7`：能启动，`exact`/`toolcheck`/`visioncheck` 通过、decode 速度不变，
但 prompt cache 掉到 0.2 GiB，`tools/prompt_reuse.py 30000` 失败（32k 的后续轮只复用了 4.7%，重新 prefill 13.8 s）。多轮场景等于每轮重读历史，
所以默认保留 5；**本仓库部署改用 `PARALLEL=4`** 以留出更多 prompt cache。要更多并发，应降低 `CONTEXT` 而不是压 reserve。

**262,144 是本构建的最大窗口。** TensorFold v1.3.8 的 Flash Next CUDA 引擎没有 YaRN 扩展（该家族拒绝 scaled rope），
所以更早配方提供的 1,048,576 窗口在这里不可达，`start.sh` 会拦住更大的设置。

`prepare.sh` 与 `start.sh` 在 `MemAvailable` 低于 9 GiB（`MEM_FLOOR_GIB`）时拒绝运行。满载时也请保持至少 9 GiB 空闲：
在这类机器上耗尽统一内存会直接卡死。

### 负载下的 `NV_ERR_NO_MEMORY`（issue #33）

长时间混合负载下，1.0.0 引擎会在内核日志里打出 `NV_ERR_NO_MEMORY ... _memdescAllocInternal`，而 `MemAvailable` 仍高于 30 GiB，
且没有请求失败。根因指向增长 kept prompt 状态时的 `cuMemCreate` 调用，以及必须物理连续的 64 KiB 系统内存页。
1.0.0 配方的可选缓解补丁（`TF_FLASHNEXT_SYSTEM_CACHE`、`TF_FLASHNEXT_RING_CACHE`）不在本系列里，相关设置在构建中不存在。

驱动侧办法与引擎无关：nvidia 模块参数 `NVreg_RegistryDwords="RmEnableLargePageSizeSysmemDefault=0"`（重启生效）让默认系统内存分配
从 4 KiB 起。在 1.0.0 引擎 + kernel 6.17.0-1031-nvidia 的一次 45 分钟压测里，它把 139 条消息降到 0，速度 58.6 对 62.8 tok/s。

## 配置

所有设置都在 [`scripts/config.sh`](scripts/config.sh)。可以在环境变量里覆盖（`PARALLEL=2 ./start.sh`），或写在 `start.sh` 旁边的
`.env`（`KEY=value`，环境变量优先）。

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `PARALLEL` | `5` | 同时解码的请求数；放不下（prompt + `max_tokens`）的新请求被拒。**本仓库部署用 4** |
| `CONTEXT` | `262144` | prompt + 回复窗口；262,144 为上限（本引擎无 YaRN） |
| `DRAFTS` | `1` | MTP 草稿；`0` 传 `--no-drafts` |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `1.0` / `0.95` / `20` | 默认采样；请求自身的值优先 |
| `THINKING` | `1` | 先思考再作答；`0` 传 `--no-thinking` |
| `MAX_TOKENS` | `32768` | 请求未指定时的回复预算 |
| `VISION` / `VISION_URLS` | `1` / `0` | 图像（`--vision`）；`VISION_URLS=1` 额外接受公网 `https://` URL |
| `PDF` | `0` | `1` 传 `--vision-pdf`：由引擎 PDFium 渲染的 PDF 文档 part（32 MiB、16 页，需 `VISION=1`） |
| `VIDEO` | `0` | `1` 接受 `video_url`：把 `libtfvideo.so` 放上 loader 路径并传 `--vision-video-tokens`（需 `VISION=1`） |
| `TENSORFOLD_MAX_IMAGES` / `TENSORFOLD_IMAGE_TOKENS` | `50` / `16384` | 单请求图像组数与共用行数（单张最多 4,096）；视频帧组也计入 |
| `MAX_VIDEOS` | `4` | 单请求视频数（`--vision-max-videos`，1–16），需 `VIDEO=1` |
| `TENSORFOLD_VIDEO_TOKENS` | `16384` | 单请求视频共用行数（64–262,144），需 `VIDEO=1` |
| `TENSORFOLD_VISION_WORKSPACE_MIB` | `2048` | 从 KV 预算中为视觉路径保留的内存 |
| **`TENSORFOLD_GRAMMAR_COMPILE_MS`** | **`30000`** | **补丁 `0017`：单个请求等待其 JSON schema 编译为 grammar 的最长时间。TensorFold 自 v1.2.10 起写死 2000 ms，繁忙的 Spark 上宽 enum 的 schema 需要 2–5 s，超时即 HTTP 400；本仓库设为 30 s，未设/非法值回落 2000** |
| `SERVED_NAME` | `Qwen3.8-Flash-Next` | `/v1/models` 里的模型 id |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | API 监听地址 |
| `KV_DTYPE` | `fp8` | 有损（约 98.8% top-1 一致，池约为 bf16 的 1.8 倍）；`bf16` 精确；可与 `VISION=1` 同用 |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | 引擎算池时保留的空闲量；低于此值 `prepare.sh`/`start.sh` 拒绝启动 |
| `TF_FLASHNEXT_DRAFTS` | `6` | 单轮最多草稿数 |
| `TF_FLASHNEXT_CONFIDENCE` | `-0.4` | 草稿链的停止规则：草稿概率连乘 ≥ 0.4 时继续。v1.3.7 起（`#5265`）贪婪链在多流旁也用同一规则（`TF_FLASHNEXT_SHARED_DRAFTS` 已被上游移除）。只影响草稿数量，不改变回复 |
| `TF_FLASHNEXT_CHUNK` / `TF_FLASHNEXT_CHUNK_SOLO` | `3072` / `4096` | 每次 prompt pass 的行数（有流在解码时 `3072`，独占时 `4096`） |
| `TF_FLASHNEXT_DRAFT_HEAD` | `affine4` | MTP 草稿头 4 bit；上游自 v1.3.3 起同默认，这里写出来便于 `.env` 切 `bf16`。草稿只是提议，回复不变 |
| `TF_FLASHNEXT_PROMPT_EXPERT_TILE` | `2` | NVFP4 prompt 专家在共享内存 K32 tile 上（`1` 只做 gate/up，`0` 关） |
| `TF_FLASHNEXT_PROMPT_MX128` | `640` | prompt pass 把 ≥ 该列宽的 MXFP8 投影放到补丁 `0004` 的 tile 上（含 `0014` 的共享专家）；`0` 保持精确 kernel |
| `TF_FLASHNEXT_PROMPT_EXPERT_FAST` | `1` | 补丁 `0015`：prompt pass 用 BF16 scale-folded K32 tile 跑 NVFP4 路由专家；decode/verify 仍用精确 factored kernel |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | `1` | prefill 时跳过用不到的 MTP attention/MoE，保留 MTP KV/indexer 缓存；与 `0` 逐 bit 相同 |
| `TF_FLASHNEXT_ATTN_LANES` / `TF_FLASHNEXT_FUSED_SPLIT` / `TF_FLASHNEXT_PDL` | `1` / `1` / `1` | 单次启动的共享轮 attention（`0003` 扩到 fp8 KV）、fused split-K lane 调用、Blackwell PDL（`0015`），均逐 bit 相同 |
| `TF_FLASHNEXT_READOUT_FUSED` | `1` | ≥768 行的 prompt pass 用两块融合 tile 做 BF16 hyper-connection read-out，输出字节相同；prefill 约 +4%，decode 不变 |
| `TF_FLASHNEXT_GATHER_EARLY` | `1` | 共享 decode 轮一次汇总所有流的 n-gram 行，行与回复不变；新服务器上 5 流 decode 采样 +4.7%、贪婪 +1.3%，表缓存后 +0.3% |
| `TF_FLASHNEXT_WINDOW_CHECK` | `1` | 启动自检找出「每行打分与单 token 步一致」的最宽 verify 窗口，单流 copy 窗口由 32 行扩到最多 48 行；回复不变。加载多约 15 s、每流多约 0.02 GiB prompt cache |
| `TF_FLASHNEXT_HC_UPMIX` | `1` | 补丁 `0006`：hyper-connection 上投影在自己的 epilogue 里混行；同 bit |
| `TF_FLASHNEXT_HEAD_TWOSTAGE` | `1` | 补丁 `0007`：verify pass 的 `lm_head` 分两个精确阶段；同 bit |
| `TF_FLASHNEXT_ATTN_RAW` | `1` | 补丁 `0009`：prompt attention 直接 stage fp8 KV code，在寄存器里用 `sm_121a` 的 `e4m3x2->bf16x2` 扩宽（需 fp8 KV）；同 bit |
| `TF_FLASHNEXT_WARM_ASYNC` | `1` | 补丁 `0012`：下一个 prompt chunk 的 n-gram 文件 hint 在辅助线程上跑；同 bit |
| `TF_FLASHNEXT_TABLE_WARM` | `1` | 加载后把 26.8 GiB 的 n-gram 表读进 page cache（后台约 40 s，可回收）；同 bit |
| `TF_FLASHNEXT_PROMPT_FP4_TC` | `0` | 补丁 `0008`：`1` 时 prompt 的路由 MoE `gate_up` 走块缩放 FP4 mma。**改变数值** |
| `TF_FLASHNEXT_QSA_TC` | `0` | 补丁 `0010`：`1` 时 prompt 的 QSA indexer 打分走 bf16 tensor core。改变 top-512 近似并列，回复可能不同 |
| `TF_FLASHNEXT_GDN_WY` | `0` | 补丁 `0011`：`1` 时 prompt 的 DeltaNet 递推按 WY 形式分块。非逐 bit，措辞可能不同 |
| `TF_FLASHNEXT_MOE_B16` | `0` | 补丁 `0013`：`1` 时 MoE slot 以 bf16 存放。改变数值，措辞可能不同 |
| `TF_FLASHNEXT_WARM_AHEAD` | `1` | 当前 chunk 期间为下一个 chunk 的 n-gram 行预热 page cache |
| `TF_FLASHNEXT_SAMPLED_HEADS` / `TF_FLASHNEXT_KEEP_LATE` / `TF_FLASHNEXT_SHARED_SIDE` / `TF_FLASHNEXT_GDN_LANES` | `1` | TensorFold 默认，列出便于 `.env` 关闭：批处理草稿 pass 中的采样请求、DeltaNet 行挂起不重放、共享专家走 side stream、共享轮的 DeltaNet 一步完成 |
| `TF_FLASHNEXT_HEAD_KV` | 未设 | `fp8` 让 MTP 头自己的缓存在 `KV_DTYPE=fp8` 下也用 fp8（补丁 `0003`） |
| `CHECKPOINT` | `nvfp4` | `nvfp4` 服务 NVIDIA FP4 checkpoint；`int4` 本分支不支持。`MODEL_ID` / `MODEL_REVISION` 可覆盖 |
| `MODEL_REVISION` | `b9ce18a6…` | 服务的 checkpoint commit |
| `ABLIT` | `0` | `1` 服务带 house-qsa 去拒答 overlay 的 checkpoint（gated，需 `HF_TOKEN`） |

NVIDIA checkpoint 的 NVFP4 n-gram 表（26.8 GiB）由宿主从磁盘读：默认 `TF_FLASHNEXT_GATHER_READ=pread` 并对下一个 prompt chunk
做 read-ahead（`TF_FLASHNEXT_WARM_AHEAD=0` 关掉）。

### 思考与采样

默认先思考。请求里可用 `temperature`、`top_p`、`top_k`、`seed` 覆盖默认（`temperature: 0` 即贪婪）。
`"chat_template_kwargs": {"enable_thinking": false}` 不思考直接答；`"chat_template_kwargs": {"reasoning_effort": "low"}`（或
`"medium"`、`"xhigh"`）设置推理强度。思考内容回到 `reasoning_content`，正文在 `content`。`max_tokens` 太小会得到空 `content`
（因为还在思考）。

- **思考用光 `max_tokens`**：`thinking_budget`（请求字段；也可作为服务器默认 `--thinking-budget N`，例如
  `./start.sh restart --thinking-budget 4096`）在该数量的回复 token 后强制关闭思考块，让正文开始（关闭发生在引擎 lanes 里，
  所以 drafted 与串行回复在同一 token 处截断）。`reasoning_effort: low` 与 `enable_thinking: false` 是另两个杠杆。
- **不给 `seed` 时，采样请求每次抽一个新种子**（TensorFold 自 v1.1.4 起如此，与 OpenAI API 一致）；显式 `seed` 优先。
  要可复现就传 `seed`，或用 `--prompt-seed` 启动（引擎从 prompt 的 token id 派生种子，同一 prompt 得到同一采样回复，
  `"draft": false` 的对照也可复现；`tools/exact.py` 与采样一致性检查就是这样跑的）。`TENSORFOLD_SEED_SALT=<整数>` 一次性改变所有派生种子。
- **非零 `presence_penalty` / `frequency_penalty` 会被 HTTP 400 拒绝**（"not supported by backend 'cuda': send 0 or leave them out"）：
  TensorFold（v1.2.7 起）只为其他 CUDA 家族实现它们，Flash Next 直接拒；v1.1.4 是接受并忽略。模型卡里带
  `presence_penalty: 1.5` 的客户端必须去掉。`repetition_penalty` 仍被接受但无效果；`temperature: -1` 这类越界值不会被校验。
  靠 `top_p`、`top_k`、`min_p`、`temperature` 控制重复。
- **思考里出现控制 token 会结束该轮。** 引擎在 checkpoint 的结束 token 上停（`eos_token_id` 里的 `<|endoftext|>` 248044 与
  `<|im_end|>` 248046；报告里也见到 `<|im_start|>` 248045 让回复直接停）。若模型在思考中写出其中一个（例如在分析里引用它），
  回复会在那里停止，`finish_reason: "stop"`、`content` 为空、`reasoning_content` 被截断
  （[#76](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/76)）。客户端可以把「`stop` 且 `content` 为空」
  当作失败轮，用 `enable_thinking: false` 重试。
- **`tool_choice: "required"`、具名函数与结构化输出**由 `libtfgrammar.so`（xgrammar）强制实现；镜像从 TensorFold 的 shim 编译它
  （钉扎 xgrammar v0.2.8），**不是**用 release 里的预编译副本。补丁 `0017` 把编译上限做成 `TENSORFOLD_GRAMMAR_COMPILE_MS`
  （本仓库 30 s，TensorFold 自身是 2 s）：繁忙 Spark 上结构化工具调用的 schema 编译超过 2 s 就会 400。关掉思考时 `required`
  仍不给模型思考空间：grammar 从第一个 token 就强制一个调用，函数再从那个起点里挑；工具多时这个挑选可能不如 `auto` 相关。
  建议保持思考开、用 `auto` 加一句「调用工具」的指令，或在 `tool_choice` 里直接点名函数。

### API 说明

- 端点：`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`（Anthropic）与
  `/v1/messages/count_tokens`、`/v1/models`、`/tokenize`、`/detokenize`（也可在 `/v1/` 下）、`/health`，以及 Prometheus `/metrics`。
- HTTP 400 拒绝：`logprobs: true` / `top_logprobs`（无 token 概率）、`n` 不为 1。
- `"draft": false` 不使用草稿，作为串行基准。
- 工具调用可用，包括 `tool_choice: "required"`、具名函数与 Anthropic 的 `{"type": "any"}`：回复必然以一个工具调用开头。
- 会话的下一轮会从其较早轮次保留的状态续算（图像同理；图像变化时只续算到其第一行）。
- 结构化输出（`response_format` + JSON schema、`guided_*` 字段）由 `libtfgrammar.so` 强制，回复按 schema。没有该库时
  （手工跑的 `tensorfold-native`）返回 HTTP 400。
- **KV 池满时新请求被拒**，不排队：准入按 prompt + `max_tokens` 预留；kept prompt 状态共用该池，准入会先释放它们，
  所以只有在「全部可释放状态都释放后仍放不下」时才拒。prompt + `max_tokens` 恰好等于 `--context` 的请求会被准入（草稿行在窗口之外），
  逐步用 `tools/context_boundary.py` 检查过；超限的流式请求会在流内以错误结束。
- **流式心跳**：补丁 `0016` 让 `--sse-keepalive`（默认 15 s）在「距上一次真正写给客户端」超过周期时发出。注意：
  **经过 LiteLLM 等会解析 SSE 并重组帧的代理时，注释行会被丢弃**，此时上游心跳不能传到最终客户端；需要在代理侧另加心跳。

## 补丁清单

`patches/*.patch` 是本配方对 TensorFold v1.3.8（commit `fb00ac31`）的改动，由 `scripts/prepare.sh` 在 checkout 根目录用
`git apply` 依序应用。草稿回复仍有校验：drafted 回复必须与 `"draft": false` 一致。

| 补丁 | 作用 |
| --- | --- |
| `0002` | 图像预算 16,384 token。NVIDIA 量化视觉塔（MXFP8 attention、NVFP4 MLP 与 merger 在加载时解码为 bf16）在 v1.3.2 之前是补丁 `0001`；TensorFold 自 v1.3.3（`#3727`）起自己加载 |
| `0003` | Flash Next 的 `--kv-cache fp8`（单 rank、连续缓存）：五个满 262,144 窗口放进 bf16 只能放三个的空间。fp8 attention reader 把下一个 tile 留在寄存器、支持 `TF_FLASHNEXT_ATTN_LANES=1`，并在流容量允许时让 MTP 头缓存保持 bf16 |
| `0004` | prompt pass 把 ≥ `TF_FLASHNEXT_PROMPT_MX128` 列的 MXFP8 投影放到 128×128 tile（≤128 行用 64×64）并把 block scale 折进权重：一次 fp32 K 求和，约为精确 kernel 的 1.4–1.65 倍，prefill +7–9%。prompt 行不再逐 bit 等于精确 kernel（在舍入界内；某行的字节不依赖其 chunk，所以回复在 drafted/batched 下仍一致）；`TF_FLASHNEXT_PROMPT_MX128=0` 关闭 |
| `0005` | CUDA 引擎的视频 part：Flash Next 把模板的 `<\|video_pad\|>` 组提供给服务器（采样器与 patchifier 是 TensorFold 的 `core/qwen_vl/video.zig`），共享 media plan 能在图像行旁读视频行。只有 `VIDEO=1` 把 `libtfvideo.so` 放上 loader 路径才会真正解码 |
| `0006` | prompt pass：hyper-connection 上投影在自己的 epilogue 里混行（`fn_hc_up_mix_k32`），MXFP8 共享专家的 down 直接写自己的 slot。同 bit；`TF_FLASHNEXT_HC_UPMIX=0` 回退 |
| `0007` | verify pass 的 `lm_head` 分两个精确阶段（可证明的界 + 精确 BF16 兜底），与 v1.3.7 的批量 `drawsMany` 组合。同 bit；`TF_FLASHNEXT_HEAD_TWOSTAGE=0` 回退 |
| `0008` | 可选 W4A4：prompt pass 的路由 MoE `gate_up` 走 Blackwell 块缩放 FP4 mma（`sm_121a` `mxf4nvf4`）。**改变数值**：`TF_FLASHNEXT_PROMPT_FP4_TC=1` 开启，默认 `0` |
| `0009` | prompt attention 对 fp8 KV 缓存 stage 原始 code，在寄存器里用 `sm_121a` `e4m3x2->bf16x2` 转换（`fn_attn_fused_kv8_raw`，每 SM 4 个 CTA），attention 约快 25%。同 bit；`TF_FLASHNEXT_ATTN_RAW=0` 回退 |
| `0010` | 可选：prompt pass 的 QSA indexer 块打分走 bf16 tensor core（`fn_qsa_scores_tc`，约 3 倍 SIMT）。改变 top-512 近似并列，回复可能不同；默认 `0` |
| `0011` | 可选：prompt pass 的 DeltaNet（GDN）递推按 WY 形式分块。非逐 bit（bf16 舍入翻转），回复措辞可能不同；默认 `0` |
| `0012` | 下一个 prompt chunk 的 n-gram 文件 hint 在辅助线程上跑，该 chunk 的 step 在 pass 结束时 join，替代每个满 chunk 前 120–160 ms 的宿主空档。同 bit；`TF_FLASHNEXT_WARM_ASYNC=0` 回退 |
| `0013` | 可选：MoE slot 用 bf16，把 down kernel 写与 write-back 读的字节减半（<256 行的 pass 仍 fp32，读时舍入）。**改变数值**；默认 `0` |
| `0014` | strided MXFP8 prompt tile（直接写 `y` 的 slot，省掉 `sharedScatter`），以及 `fuse_split_n` 以下共享专家 gate+up 的分组 MXFP8 `qmmf` decode 启动 |
| `0015` | BF16 scale-folded NVFP4 prompt 专家 K32 tile（`TF_FLASHNEXT_PROMPT_EXPERT_FAST=1`，仅 prompt pass）、Flash Next `qmmf` decode lane 上的 Blackwell PDL（`TF_FLASHNEXT_PDL=1`），以及为 `0006`–`0015` 补上严格的 `environment.zig` 注册 |
| **`0016`** | **SSE 心跳按「流最后一次真正写入」计时，并在每个循环 pass 都检查。TensorFold（v1.2.7 到 v1.3.8 相同）按「生成循环最后一次交给输出」计时且只在 token chunk 之间检查，于是一个被 one-call 策略扣住的回复（`parallel_tool_calls: false`：调用的每个 delta 都进策略、没有一个到客户端）被当成「写过」，整段调用期间流是静默的；带 idle 超时的客户端会走掉，而引擎继续解码到调用结束。回复不变；扣住期间客户端离开能在周期内被发现。单元测试 `zig build test-keepalive-held-host`** |
| **`0017`** | **`TENSORFOLD_GRAMMAR_COMPILE_MS`：单个请求等待 grammar 编译的最长时间（TensorFold 自 v1.2.10 起写死 2000 ms，release 里的 `libtfgrammar.so` 也保持它，所以镜像改为从 shim 源码编译该库）。未设为 2000，本配方设 30000。繁忙 Spark 上宽 enum 的 schema 编译需 2–5 s，GSDJ Sense 的强制工具调用曾在一小时内 5 次撞上 2 s 上限收到 HTTP 400** |

v1.1.4 构建曾有 17 个补丁。TensorFold 自 v1.2.7 起已自带其中大部分，本配方在 `scripts/config.sh` 里为它们设好开关：

| v1.1.4 补丁 | 在 TensorFold（v1.2.7 起）中的形态 |
| --- | --- |
| `0004` prompt 专家 tile | 上游可选的 K32 staging，改编自它（`TF_FLASHNEXT_PROMPT_EXPERT_TILE=2`） |
| `0006`、`0014`、`0015` prefill kernel | MXFP8 prompt tile 在本仓库是补丁 `0004`；其余是上游自己的 prompt 工作。融合 HC2 read-out、drain-free chunk 与更大的 head 分块未移植（合计约 1%） |
| `0007` 批处理 head 中的采样流 | 上游默认开启（`TF_FLASHNEXT_SAMPLED_HEADS`） |
| `0008`、`0011` GPU top-k 候选、宿主抽取 | 上游的 `fn_row_topk` 候选，默认开启（`TF_FLASHNEXT_GPU_TOPK`）；宿主抽取线程未移植 |
| `0009` 轮次成本模型 | 放弃（原本就关） |
| `0010` 一次取所有 lane 的 n-gram 行 | 上游：共享 pass 在一个线程上汇总所有 lane 的行 |
| `0012` DeltaNet 行保持挂起 | 上游默认开启（`TF_FLASHNEXT_KEEP_LATE`） |
| `0013` `pread` n-gram reader、read-ahead、chunk tail | 上游的位置读取是 Linux 默认（`TF_FLASHNEXT_PLE_IO`），`TF_FLASHNEXT_WARM_AHEAD` 是其 read-ahead；草稿 token 的 read-ahead 与 tail 规则未移植 |
| `0016` 共享专家 side stream、lane 批量 DeltaNet | 上游默认开启（`TF_FLASHNEXT_SHARED_SIDE`、`TF_FLASHNEXT_GDN_LANES`） |
| `0017` 连乘停止规则 | 上游默认 `TF_FLASHNEXT_CONFIDENCE=-0.4`（v1.3.7 `#5265` 起多流旁也用） |

未移植的部分现在是否仍重要，需要在新构建上测，目前未测。

## 检查工具

`tools/` 直接和运行中的服务通信（`API_URL`，默认 `http://127.0.0.1:8888`，或 `PORT`）：

| 脚本 | 作用 |
| --- | --- |
| `tools/exact.py` | 贪婪回复：drafted、`"draft": false`、并发三种方式必须一致 |
| `tools/toolcheck.py` | 数组参数的工具调用必须回来成 JSON 数组 |
| `tools/needle.py` | ~200,000 token prompt 里的暗号 |
| `tools/prompt_reuse.py` | 续算的 prompt 与全新的一致 |
| `tools/bench.py` | 8k–128k prefill 与短 decode |
| `tools/bench_streams.py` | 1–5 并发 decode（prose/code，含 TTFT）与 4k–128k prefill，取 3 次中位数 |
| `tools/context_boundary.py --context N` | 恰好填满 `--context` 的 prompt+回复成功，多一 token 被拒 |
| `tools/visioncheck.py` | 图像输入：模型能说出红圆与蓝方 |
| `tools/test_*.py` | 离线测试（README 声明、harden 配方、INT4 拒服、PDF/视频输入等） |

## 仓库结构

```
start.sh      首次准备并启动服务
stop.sh       停止
scripts/      prepare.sh, config.sh, harden.sh, publish-image.sh, banner.sh, ablit_view.py
patches/      本配方的改动，应用在 TF_REF 的 TensorFold v1.3.8 上
tools/        检查脚本
.github/      issue / PR 模板
README.md     本文件（中文，默认）
README.en.md  英文版
CREDITS.md    构建所依赖的人与项目
CHANGELOG.md  升级与实测记录
NOTICE        第三方声明
```

## 许可

MIT，见 [`LICENSE`](LICENSE)。模型权重从 Hugging Face 下载、不属于本仓库，遵循 checkpoint 自身许可（`ABLIT=1` 的 overlay 继承
NVIDIA 与 Qwen 许可并有自己的 Responsible Use Agreement）：默认 NVIDIA FP4 checkpoint 遵循
[NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/)
（其基座 Qwen3.8 Flash Next 遵循 Qwen Community License 1.0）。

**镜像里的第三方软件。** `scripts/prepare.sh` 构建的镜像基于 NVIDIA PyTorch 容器 `nvcr.io/nvidia/pytorch:26.07-py3`，
作为增值运行时镜像再分发。其中的 NVIDIA 软件受 NVIDIA Software License Agreement 与 Product-Specific Terms for NVIDIA AI Products
约束，容器每次启动都会打印。上面的 MIT 只覆盖本仓库的脚本。

## 致谢

- **引擎**：[TensorFold](https://github.com/ashhart/TensorFold) 与其 Zig 引擎（release
  [v1.3.8](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8)），作者 Ash Hart（[ashhart](https://github.com/ashhart)）与
  [TensorFold contributors](https://github.com/ashhart/TensorFold/graphs/contributors)。
- **Zig CUDA 服务路径与 CUDA 家族注册**：Jürgen Schmied（[jschmied](https://github.com/jschmied)），TensorFold PR #443。
- **`patches/` 中的 `0002`–`0004`、`0006`–`0013`**：由 MiaAI-Lab 编写（MIT），修改 TensorFold 自己的 Flash Next CUDA 引擎；
  完整来源清单见 [`CREDITS.md`](CREDITS.md)。
- **`0014`–`0015`（v1.3.8 Spark 优化栈）**：来自上游 PR
  [#94](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/94)（AlexanderYW）。
- **`0016`（扣住期间的 keepalive）与 `0017`（grammar 编译上限）**：本 fork（[eug3](https://github.com/eug3)）。
- **`0005`（视频 part）**：[chai-md](https://github.com/chai-md) 的
  [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90)，MiaAI-Lab 移植。
- **模型**：Qwen 团队的 [Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)。
- **默认 checkpoint**：NVIDIA 的 [FP4 QAD export](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)。
- **图像与视频输入**：改编自 MiaAI-Lab 的单 Spark 补丁 0008/0009 与 TensorFold 的视觉代码；用到 Hugging Face transformers、
  PyAV、FFmpeg 与 Pillow。
- **FP8 KV 格式**：改编自 MiaAI-Lab GLM 配方的 `0038-glm-kv-fp8`。
- **满窗准入修复与 `tools/context_boundary.py`**：[321sssrt-bit](https://github.com/321sssrt-bit)。
- **grammar 运行时**：[xgrammar](https://github.com/mlc-ai/xgrammar)（MLC-AI，Apache-2.0），编译进镜像的 `libtfgrammar.so`。
- **[Zig](https://ziglang.org)** 与 NVIDIA [PyTorch 容器](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)。
- **基准工具**：[sparkDash](https://github.com/MiaAI-Lab/sparkDash)。

完整清单见 [`CREDITS.md`](CREDITS.md)。

## 回滚

两台机器都保留着 v1.2.7 的镜像 `tensorfold-qwen38:v1.2.7-93a2e93`：

```bash
git checkout 4238157 && ./start.sh    # 约 60 s 回到 v1.2.7 配方与镜像
```
# Windows RTX 50 系列部署 Qwen4 并接入 OpenCode

本仓库基于 [appergb/Qwen4-8G-Turbo](https://github.com/appergb/Qwen4-8G-Turbo/tree/94409cf4dd2dd625519725951046da106445aea5)。本分支为计算能力 **12.0（SM120）** 的显卡编译 PolyStrata，在本机运行 Qwen4-35B-A3B Heretic v3 Q4_K_Pure，再通过 Responses API 接入 OpenCode CLI。

验证环境为 Windows 11 x64、RTX 5070 Ti Laptop 12 GB、Ryzen 9 9955HX、32 GB 内存。默认单会话、256K 上下文、16 个 CPU 线程、896 MiB 显存预留。其他 50 系型号未逐一验证。

## 1. 准备环境

建议在 NVMe SSD 上预留 100 GB。模型和配套文件约 52.94 GiB，还需要空间存放构建文件、依赖及会话缓存。以下命令使用 PowerShell。

| 下载 | 安装选项 |
| --- | --- |
| [NVIDIA 驱动](https://www.nvidia.com/Download/index.aspx) | 选择对应的 RTX 50 系列和 Windows 版本，驱动须支持 CUDA 13.2 |
| [Git for Windows](https://git-scm.com/download/win) · [uv](https://docs.astral.sh/uv/getting-started/installation/) | 用于获取源码和创建独立的 Python 3.12 环境 |
| [Visual Studio 2026 或 Build Tools](https://visualstudio.microsoft.com/downloads/) | 选择“使用 C++ 的桌面开发”，包括 MSVC x64、Windows SDK、适用于 Windows 的 C++ CMake 工具 |
| [CMake](https://cmake.org/download/) · [Ninja](https://github.com/ninja-build/ninja/releases) | 若命令行找不到这两个工具，安装并加入 PATH |
| [Node.js 24 LTS](https://nodejs.org/en/download) | 包含安装 OpenCode 所需的 npm |

安装后重新打开 PowerShell，确认工具可用。第一条命令的计算能力应为 12.0。

~~~powershell
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
git --version
uv --version
cmake --version
ninja --version
node -v
npm.cmd -v
~~~

## 2. 获取代码并安装依赖

以下示例在当前目录创建一个新文件夹。建议使用较短的英文路径，后续命令都在仓库根目录执行。

~~~powershell
git -c core.autocrlf=false clone https://github.com/qiu26258-beep/Qwen4-8G-Turbo.git Qwen4-RTX50
cd Qwen4-RTX50
uv venv --python 3.12
uv pip install -r setup_tools/requirements-local.txt
~~~

## 3. 编译 SM120 推理引擎

~~~powershell
.\.venv\Scripts\python.exe rtx50.py build
~~~

[构建脚本](setup_tools/build_sm120.py) 从 [NVIDIA CUDA 13.2.1 清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.1.json) 下载所需组件到本仓库的 `.rtx50`。脚本校验 [PolyStrata 固定版本源码包](https://codeload.github.com/simplexai-labs/PolyStrata/tar.gz/5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30)，应用[上游补丁](native/qwen4-sm89.patch)，再用 [CMake 和 Ninja](setup_tools/build_sm120.cmd) 编译 `120-real`。

如果访问 GitHub 或 NVIDIA 超时，先确认当前终端能访问上面的下载链接。使用本机 HTTP 代理时，可在当前窗口设置 `$env:HTTPS_PROXY` 为实际代理地址后重试。

看到 `SM120` 和 SHA-256 即构建成功。为兼容原加载器，可执行文件仍叫 `lowbit/poly/qwen4-sm89.exe`。本次构建的架构和哈希保存在 `.rtx50/build-sm120.json`，请保留该目录。

## 4. 下载模型并校验

~~~powershell
.\.venv\Scripts\python.exe rtx50.py fetch
.\.venv\Scripts\python.exe rtx50.py check
~~~

脚本从两处取文件。第一处提供模型分片和辅助文件，第二处提供服务额外加载的 Q8 表。两份 GGUF 分片都要保留。

| 文件 | 固定版本下载 |
| --- | --- |
| Heretic v3 Q4_K_Pure | [分片 1](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64/resolve/b2b2b0f5c172d74ecf44db8c5e983099e8055d35/lowbit/Heretic-v3-Q4_K_Pure/Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00001-of-00002.gguf) · [分片 2](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64/resolve/b2b2b0f5c172d74ecf44db8c5e983099e8055d35/lowbit/Heretic-v3-Q4_K_Pure/Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00002-of-00002.gguf) |
| DFlash2、分词器、专家配置及配套文件 | [TRIPqing 发布目录](https://huggingface.co/TRIPqing/Qwen4-8G-Turbo-Win64/tree/b2b2b0f5c172d74ecf44db8c5e983099e8055d35) |
| Q8_0 PLE，约 20.27 GiB | [ISTA-DASLab 的 n-gram 表](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) |

如果 Hugging Face 直连超时，可以仅为当前 PowerShell 窗口选择[镜像站](https://hf-mirror.com/TRIPqing/Qwen4-8G-Turbo-Win64)，然后重跑下载和校验。下载中断时保留 `.part` 和 `.ranges` 文件。脚本按 8 MiB 分块续传，完成后核对完整文件的 SHA-256。

~~~powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
.\.venv\Scripts\python.exe rtx50.py fetch
.\.venv\Scripts\python.exe rtx50.py check
~~~

校验结束应显示 `Configured context: 262144` 和 `912 published tensors`。

## 5. 启动本机服务

~~~powershell
.\.venv\Scripts\python.exe rtx50.py start
.\.venv\Scripts\python.exe rtx50.py status
~~~

等待状态变为 `ready`。服务仅监听 `127.0.0.1:8051`。如果端口已占用，可先在当前 PowerShell 执行 `$env:RTX50_PORT = "18051"`，后续命令保持相同端口。

首次运行 `check` 或 `start` 时会生成本地密钥 `config/key.local.txt` 和 OpenCode 配置 `config/opencode.local.json`。配置通过文件引用读取密钥。请勿分享密钥或提交本地运行目录。

## 6. 用 OpenCode 调用 Qwen4

安装 [OpenCode CLI](https://opencode.ai/docs/)，以下命令固定使用验证过的 2.6.6 版本。

~~~powershell
npm.cmd install -g @opencode/cli@2.6.6
opencode.cmd --version
~~~

先做一次工具调用验证。以下命令会创建临时项目，在里面写入一串随机字符，再让 OpenCode 调用本地模型读取文件。比较最后的回复与屏幕上打印的验证串。

~~~powershell
$demo = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
$code = [guid]::NewGuid().ToString()
$code | Set-Content -Encoding ascii (Join-Path $demo.FullName "note.txt")
$code
.\.venv\Scripts\python.exe rtx50.py opencode $demo.FullName --prompt "Read note.txt with the read tool. Return only its contents."
~~~

日常使用时，将下方路径替换为自己的项目目录。启动器会检查服务、预热空闲模型，再进入 OpenCode。

~~~powershell
.\.venv\Scripts\python.exe rtx50.py opencode "D:\Projects\MyApp"
~~~

在 OpenCode 中输入 `/models`，确认当前模型为 `qwen-sm120/Qwen4-35B-A3B`。启动器只向本次 OpenCode 进程传入 `OPENCODE_CONFIG`，不覆盖用户全局配置。项目自己的配置可能覆盖默认模型。

| 连接项 | 默认值 |
| --- | --- |
| API 基址 | `http://127.0.0.1:8051/v1` |
| 协议 | `@opencode/ai/providers/openai-compatible/responses` |
| 请求路径 | `POST /v1/responses` |
| 上下文 / 单次输出上限 | 262144 / 16384 token |

服务不支持 `/v1/chat/completions`。如果看到这个路径的 404，请检查 [OpenCode 提供方配置](https://opencode.ai/docs/providers/) 中的 Responses 协议。

启动器为每个窗口使用独立的 OpenCode 进程。退出最后一个窗口或最后一条单次命令结束后，本机服务会等待约 2 秒，确认没有排队或正在执行的请求，再卸载模型。直接关闭终端也能通过启动进程的身份检测触发回收。API 仍会监听本机端口，下一次使用会重新加载模型。

若自行配置 OpenCode，可在本地提供方上设置 `"headers": {"X-Qwen-Client": "opencode"}`。服务收到带标记的本机请求后会检查同一用户的 OpenCode 客户端，忽略后台 `serve` 进程。其他项目仍有 OpenCode 客户端时也可能延迟卸载。空闲 15 分钟的回收机制仍然生效。

需要连同 API 一起停止时执行以下命令。

~~~powershell
.\.venv\Scripts\python.exe rtx50.py stop
~~~

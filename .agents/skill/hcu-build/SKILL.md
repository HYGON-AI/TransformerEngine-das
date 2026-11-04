---
name: hcu-build
description: 在 HCU（海光 DCU）环境中编译并安装 TransformerEngine，流程与 .github/workflows/pr-test-hcu.yml 保持一致。当用户要求在 HCU/DCU 上编译、打 whl 包、安装 TransformerEngine，或复现 CI 的编译步骤时使用。
---

# 在 HCU 上编译 TransformerEngine

`.github/workflows/pr-test-hcu.yml` 和 `.github/scripts/compile.sh` 是唯一的依据。DTK、torch、AICC 和 pip 源的版本经常变化，所以本文件不写死版本，每次都先从 workflow 里读取：

- `TORCH_VERSION`：workflow 顶层 `env` 里 `inputs.torch-version` 的默认值
- DTK 包：workflow 顶层 `env` 里 `DTK_PKG` 的默认值

所有命令都在仓库根目录用 bash 执行。每一步确认成功后再进行下一步；失败时先报告错误，不要跳过。

`compile.sh` 和 `test.sh` 通过 `GITHUB_WORKSPACE` 定位仓库根目录，在 CI 之外执行前必须先设置：

```bash
export GITHUB_WORKSPACE=$(git rev-parse --show-toplevel)
export TORCH_VERSION=<从 workflow 读取的版本>
```

## 0. 前提条件

编译 TransformerEngine 需要 DTK、AICC、torch 和一些依赖包。先检查哪些已经装好，已装好的跳过：

```bash
ls /opt/dtk/env.sh /opt/dtk/bin/aicc
python3 -c "import torch; print(torch.__version__)"
```

### 安装 DTK

```bash
wget http://42.228.13.241:18000/dtk-pkg/dtk26.10/DTK-26.10-Rocky8.6-x86_64.tar.gz
tar -xzf DTK-26.10-Rocky8.6-x86_64.tar.gz -C /opt/
ln -s /opt/dtk-26.10-Rocky8.6-x86_64 /opt/dtk
source /opt/dtk/env.sh
```

解压后的目录名以实际为准（`ls -d /opt/dtk-*`），软链接要指向它。

### 安装 torch

```bash
mkdir -p ~/.pip
cat > ~/.pip/pip.conf << EOF
[global]
    index-url = http://10.16.1.201:9929/nightly/dtk2610/+simple/
    trusted-host = 10.16.1.201
EOF
pip install torch==${TORCH_VERSION}
```

### 安装 AICC

```bash
bash .github/scripts/hcu_llvm_installer.sh
```

常用参数：

```bash
bash .github/scripts/hcu_llvm_installer.sh                                             # 默认装最新版本（版本号最高，该版本内日期最新）
bash .github/scripts/hcu_llvm_installer.sh --major 2.0.0                               # 指定大版本号，装该版本中日期最新的包
bash .github/scripts/hcu_llvm_installer.sh --version 2.0.0+dtk26042.2609071657.ga995da # 指定完整版本，精确匹配该包
bash .github/scripts/hcu_llvm_installer.sh --commit g16beee                            # 指定 commit（可省略前缀 g，支持短 hash 前缀匹配）
bash .github/scripts/hcu_llvm_installer.sh --dtk-dir /opt/dtk                          # 指定 dtk 安装目录，默认 /opt/dtk
bash .github/scripts/hcu_llvm_installer.sh --dry-run                                   # 只打印将要下载安装的包，不实际安装
bash .github/scripts/hcu_llvm_installer.sh --keep                                      # 安装成功后保留下载的 run 包（默认自动删除）
```

安装完成后确认 `/opt/dtk/bin/aicc` 存在。

## 1. 安装依赖库

系统库：

```bash
yum install -y libaio-devel libaio
```

编译依赖（`compile.sh` 里的 `install_dependencies` 没有被调用，需要手动安装）：

```bash
pip install wheel pydantic importlib-metadata packaging pybind11 pandas psutil \
    nvdlfw_inspect==0.2.2 setuptools==79.0.1
```

测试还需要与 torch 版本匹配的 Python 包，与 workflow 的 `install test deps` 步骤一致：

```bash
source /opt/dtk/env.sh
bash .github/scripts/install_with_torch.sh triton ${TORCH_VERSION}
bash .github/scripts/install_with_torch.sh flash_attn ${TORCH_VERSION}
```

`install_with_torch.sh` 会根据给定的 torch 版本，从内部源里选出匹配的包版本安装：

```
用法：install_with_torch.sh <package> <torch_version> [package_version] [--dry-run]

torch 版本格式：
  2.10.0  -> torch2100
  2.10    -> 优先 torch2100，其次 torch210
  2100    -> torch2100

package_version 是 wheel 版本的前缀，例如：
  "3.6.0" 匹配 3.6.0+dtk2604.torch2100.<date>.g<hash>
  "3.6"   匹配 3.6.x

退出码：0 成功；2 参数错误；3 pip index 查询失败；4 没有匹配的版本；5 pip install 失败
```

## 2. 执行编译脚本

`.github/scripts/compile.sh` 是 TransformerEngine 的编译脚本。它会先检查 DTK、AICC、torch 是否已安装，缺任何一个就退出；然后 clone 3rdparty 依赖、下载 nightly blas 覆盖 DTK，最后执行 `python3 setup.py bdist_wheel`。

**执行前告诉用户以下副作用：**

- 会执行 `rm -rf 3rdparty/*`，git 子模块 cutlass、nccl-extensions 也会被删除，之后可用 `git submodule update --init` 恢复
- 会用 nightly blas 覆盖 `/opt/dtk/lib` 和 `/opt/dtk/include`

```bash
bash .github/scripts/compile.sh 2>&1 | tee build.log
```

编译耗时较长，用后台方式运行并把日志写到文件。编译成功后会在 `dist/` 目录生成 whl 包，用以下命令安装：

```bash
pip install dist/*.whl
```

如需 manylinux 包，再执行 `bash .github/scripts/repair_manylinux.sh`（需要先 `pip install auditwheel`）。

## 3. 验证

在仓库外执行，确保导入的是安装好的包，而不是源码目录：

```bash
source /opt/dtk/env.sh
(cd /tmp && python -c "import transformer_engine, transformer_engine.pytorch; print(transformer_engine.__version__, transformer_engine.__file__)")
```

向用户报告：

- whl 的文件名
- `transformer_engine.__version__`，以及导入路径是否在 site-packages 下
- torch 版本和 `torch.cuda.is_available()` 的结果

只有这一步通过，才能说编译成功。

## 4. 执行单元测试

只在用户要求时执行。

- 冒烟测试（与 workflow 的 `run pr tests` 一致）：
  ```bash
  source /opt/dtk/env.sh
  python3 -m pytest --tb=auto tests/pytorch/test_sanity.py
  ```
- 全量测试：会并行跑 L0_cppunittest、L0_pytorch_debug_unittest、L0_pytorch_unittest、L1_pytorch_distributed_unittest，日志在 `reports/logs/`：
  ```bash
  bash .github/scripts/test.sh
  ```

## 排错

| 现象 | 处理 |
| --- | --- |
| `PyTorch is not installed` | `compile.sh` 丢掉了 `import torch` 的 stderr，要单独运行 `python -c "import torch"` 看完整报错 |
| `DTK is not installed` / 找不到 `hipcc` | 确认 `/opt/dtk/env.sh` 存在，且 DTK 解压完整、软链接正确 |
| `AICC is not installed` | 确认 `/opt/dtk/bin/aicc` 存在，重新执行 `hcu_llvm_installer.sh` |
| `Workspace:` 后面为空，或 `cd` 到了错误目录 | 没有设置 `GITHUB_WORKSPACE`，见开头 |
| blas 目录列表 404（如 `nightly/dtk2610/latest/`） | blas 目录名格式是 `dtk-26.10`，检查 `BLAS_DTK_VERSION`，不要用 `env.sh` 设置的 `DTK_VERSION` |
| `未找到匹配变体` | `VARIANT` 拼写不对，从脚本列出的可用包名中选一个 |
| `git clone` 失败 | 无法访问 gh-proxy.org，告诉用户需要配置网络或代理 |
| 找不到 `libaio` 头文件或库 | 确认第 1 步的 `yum install` 已成功 |
| 导入或运行时缺少 Python 包 | 读 `compile.sh` 的 `install_dependencies`，向用户说明后按其中的命令安装 |
| `install_with_torch.sh` 退出码为 4 | 内部源没有匹配当前 torch 版本的包。把脚本列出的可用 torch tag 告诉用户，由用户决定版本 |
| 无法访问内部 pip 源或 `/ArchivedFile` | 当前环境不在内网或没有挂载，告诉用户。不要改用公共源，否则装到的不是 HCU 版 torch |

## 约束

- 不要提交或推送任何改动，除非用户明确要求。
- 不要修改 workflow 或 `compile.sh` 来绕过问题，除非用户要求。发现它们有问题时告诉用户。
- 不要上传 whl（workflow 中的 `CIUpload` 步骤），除非用户明确要求。
- 不要运行测试，除非用户要求。

# 从零开始：编译 EzPC 与 CKKS-MPC SCI/tests 可执行文件

本文说明如何**从零**编译 **EzPC** 编译器，以及 **CKKS-MPC** 仓库中 `SCI/tests` 下的可执行程序（如 `ckks_bert_large_main`、`bolt_bert_large`）。

---

## 一、环境要求

### 1.1 系统与基础工具（Linux 推荐）

- **g++**：版本 ≥ 8（建议 9）
- **cmake**：≥ 3.11（CKKS-MPC 的 SCI 需要 C++17）
- **make**
- **Git**

系统库（Ubuntu/Debian 示例）：

```bash
sudo apt update
sudo apt install -y build-essential cmake libgmp-dev libmpfr-dev libssl-dev \
    libglib2.0-dev
```

### 1.2 编译 EzPC 所需（OCaml 工具链）

- **OPAM**（OCaml 包管理器）
- **OCaml 4.10.0**
- **ocamlbuild、menhir、ocamlfind、Stdint**（通过 opam 安装）

### 1.3 编译 CKKS-MPC SCI 所需

- **Eigen 3.3**：由 CKKS-MPC 在 `SCI/extern/eigen` 自动拉取/构建
- **SEAL 4.1.1**：由 CKKS-MPC 在 `SCI/extern/SEAL` 自动拉取/打补丁/构建
- **emp-tool、emp-ot**：已在 `SCI/deps/` 中提供
- **OpenMP**：一般随 gcc 提供

---

## 二、编译 EzPC 编译器

EzPC 是 OCaml 写的编译器，生成 C++ 等后端代码。

### 2.1 安装 OPAM 与 OCaml（若未安装）

**推荐：用系统包管理器安装 OPAM（不卡住、无需交互）**

```bash
# Ubuntu/Debian：直接安装，无需 curl 或交互
sudo add-apt-repository ppa:avsm/ppa -y
sudo apt update
sudo apt install -y opam
```

若系统没有 `opam` 或版本太旧，再用官方脚本（**必须加 yes 否则会卡在交互**）：

```bash
# 方式 B：官方脚本（脚本会问安装路径等，用 yes "" 接受默认值，避免卡住）
yes "" | sh <(curl -sL https://raw.githubusercontent.com/ocaml/opam/master/shell/install.sh)
```

**然后统一执行（无论用哪种方式装的 OPAM）：**

```bash
# 初始化 OPAM（无沙箱时）
opam init --disable-sandboxing
eval $(opam env)

# 创建并切换到 OCaml 4.10.0（若提示是否继续，选 y）
opam switch create 4.10.0
eval $(opam env)

# 安装依赖
opam install -y Stdint menhir ocamlbuild ocamlfind
```

**若在 “opam switch create 4.10.0” 时卡住**：脚本在问是否继续安装，在终端输入 `y` 回车即可；或使用非交互：`opam switch create 4.10.0 --no-install` 再 `opam install -y ocaml-base-compiler.4.10.0`。

### 2.2 在 CKKS-MPC 仓库中编译 EzPC

CKKS-MPC 自带一份 EzPC，路径为：`CKKS-MPC-main/EzPC/EzPC/`。

```bash
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/EzPC/EzPC
eval $(opam env)   # 若当前 shell 未加载 opam 环境
make
```

成功后当前目录会生成可执行文件 **`ezpc`**。可用 `./ezpc --help` 验证。

若使用官方 EzPC 仓库（与 CKKS-MPC 同级的 `EzPC`），则：

```bash
cd /var/tmp/root-home/EzPC/EzPC/EzPC
eval $(opam env)
make
```

---

## 三、编译 CKKS-MPC 的 SCI 与 tests 可执行文件

CKKS-MPC 的 SCI 使用 **CMake**，依赖 **SEAL**、**Eigen**、**emp-tool/emp-ot**。可执行文件由 `SCI/tests` 下的 `bert_large_bolt` 等子目录参与构建，**必须在 SCI 根目录统一配置和编译**（不能只在 `SCI/tests` 下单独 cmake）。

### 3.1 初始化子模块（SEAL、eigen、phantom 等）

在 CKKS-MPC 仓库根目录执行：

```bash
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main
git submodule update --init --recursive
```

如需 **phantom**（README 中提到的 FHE 库），再：

```bash
# phantom 已在 .gitmodules 中配置为 SCI/extern/phantom
git submodule update --init SCI/extern/phantom

# 对 phantom 打补丁（在仓库根目录）
git apply 0001-.patch   # 若补丁在根目录；否则改为实际路径

# 然后按 phantom 仓库说明在 SCI/extern/phantom 中构建
```

**说明**：当前 SCI 的 `LinearHE` 只对接 **SEAL**，不强制依赖 phantom；若不做论文中的 phantom 实验，可先不构建 phantom。

### 3.2 构建 SEAL 与 Eigen（由 CMake 自动触发）

首次在 `SCI/build` 中运行 cmake 时，若未检测到已安装的 SEAL 4.1.1 和 Eigen 3.3，会：

- 若 `extern/SEAL` 存在：对 `extern/SEAL` 执行 `cmake` 并 `--build . --target install`，并应用 `cmake/seal.patch`
- 若 `extern/eigen` 存在：在 `extern/eigen/build` 中配置并安装 Eigen

因此只要 **子模块已拉取**（`extern/SEAL`、`extern/eigen` 存在），通常**无需手动先编 SEAL/Eigen**，直接进行下一步即可。

若需**仅手动先构建 SEAL**（可选）：

```bash
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/extern/SEAL
git apply ../cmake/seal.patch   # 若在 SCI 根目录：SCI/cmake/seal.patch 的路径需相应调整
# 或：从 SCI 目录执行
# git apply "${PROJECT_SOURCE_DIR}/cmake/seal.patch" 由 CMake 在 submodule 初始化时执行

mkdir -p build
cmake -DCMAKE_INSTALL_PREFIX="$(pwd)/../../build" .
cmake --build . --target install
```

Eigen 一般由 SCI 的 `src/CMakeLists.txt` 中逻辑在 `extern/eigen/build` 里自动配置安装。

### 3.3 配置并编译 SCI（含 tests）

**构建目录必须在 `SCI` 下**，例如 `SCI/build`，这样 CMake 才会同时编译库和 `tests`（包括 `bert_large_bolt` 中的 `ckks_bert_large_main`、`bolt_bert_large`）。

```bash
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI
mkdir -p build
cd build

# 配置（按论文/README 使用 NO_REVEAL_OUTPUT）
cmake -DCMAKE_INSTALL_PREFIX="$(pwd)/install" .. -DNO_REVEAL_OUTPUT=ON

# 编译并安装（含 tests）
cmake --build . --target install --parallel
```

可执行文件会出现在：

- **`SCI/build/bin/`**  
  例如：`ckks_bert_large_main`、`bolt_bert_large`。

若设置了 `CMAKE_INSTALL_PREFIX=./install`，安装后也会在 `build/install/bin/` 下有一份副本。

### 3.4 若 README 写的是 “cd SCI/tests” 的说明

官方 README 中有时写 “cd SCI/tests，mkdir build，cmake ..”。  
但 **`SCI/tests/CMakeLists.txt` 仅包含 `add_subdirectory(bert_large_bolt)` 等**，并没有定义 SCI 库目标；SCI 库是在 **`SCI/CMakeLists.txt` 和 `SCI/src/`** 中定义的。因此：

- **正确做法**：在 **`SCI`** 下建 `build`，在 `SCI/build` 里对 `..`（即 SCI 根）运行 cmake，这样会先编库再编 tests。
- 若错误地在 `SCI/tests/build` 里对 `..`（即 `SCI/tests`）运行 cmake，会缺少 SCI 库，编译会失败。

所以请以 **“在 SCI 下 build”** 为准。

---

## 四、运行 SCI/tests 可执行文件

两方安全推理通常需要两个进程（r=1 服务端，r=2 客户端），例如：

```bash
# 终端 1：服务端（端口 1234）
./bin/ckks_bert_large_main r=1 p=1234

# 终端 2：客户端（连接本机）
./bin/ckks_bert_large_main ip=127.0.0.1 r=2 p=1234
```

其他测试程序用法类似，一般形式为：

- `./<可执行文件> r=1 [p=端口]`  
- `./<可执行文件> r=2 ip=服务端IP [p=端口]`

---

## 五、故障排查简要

| 现象 | 建议 |
|------|------|
| `ezpc` 编译失败 | 确认 `opam env` 已加载、OCaml 4.10.0、menhir/ocamlbuild/ocamlfind/Stdint 已安装 |
| CMake 报找不到 SEAL | 检查 `SCI/extern/SEAL` 是否已 submodule 拉取，以及 `cmake/seal.patch` 是否在 `SCI/cmake/` 下 |
| CMake 报找不到 Eigen3 | 检查 `SCI/extern/eigen` 是否已拉取，让 CMake 在 `extern/eigen/build` 自动构建 |
| 链接/头文件错误与 emp-tool/emp-ot 相关 | 确认 `SCI/deps/emp-tool`、`SCI/deps/emp-ot` 存在且被 `SCI/CMakeLists.txt` 正确引用（CKKS-MPC 已配置） |
| 只在 `SCI/tests` 下 cmake | 改为在 **`SCI`** 下创建 `build` 并在此对 `..` 运行 cmake |

---

## 六、步骤速查（CKKS-MPC 仓库）

```bash
# 1. 子模块
cd /var/tmp/root-home/CKKS-MPC/CKKS-MPC-main
git submodule update --init --recursive

# 2. EzPC（可选，若需要 ezpc 命令行）
cd EzPC/EzPC && eval $(opam env) && make && cd ../..

# 3. SCI + tests 可执行文件
cd SCI
mkdir -p build && cd build
cmake -DCMAKE_INSTALL_PREFIX=./install .. -DNO_REVEAL_OUTPUT=ON
cmake --build . --target install --parallel

# 4. 运行
./bin/ckks_bert_large_main r=1 p=1234    # 终端1
./bin/ckks_bert_large_main ip=127.0.0.1 r=2 p=1234   # 终端2
```

完成以上步骤后，你就能从零编好 **EzPC** 以及 **CKKS-MPC SCI/tests** 中的可执行元素（如 `ckks_bert_large_main`、`bolt_bert_large`）。

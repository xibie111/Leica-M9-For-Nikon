# 2026-11-27 审计修复与验证

审计基线：[879ad635d4d55fbe350c1620f9c01aa49c6c53dc](https://github.com/xibie111/Leica-M9-For-Nikon/commit/879ad635d4d55fbe350c1620f9c01aa49c6c53dc)。本轮修复该基线上确认的 1 项 P1、8 组 P2 和 5 项 P3。保留 tele、D50、额外 EV=0、既有 AE/ADRC/TMC、gamma、LUT、模型权重和选择门限；没有加入新的影调补偿。

## 修复清单

| 编号 | 级别 | 问题 | 本轮处理 |
|---|---|---|---|
| 1 | P1 | rawpy 0.25.1 携带旧 LibRaw 解码器 | 三份依赖文件固定 rawpy 0.28.0；安装、打包、portable 和 RAW 入口检查实际运行 LibRaw 至少 0.22.1 |
| 2 | P2 | 合法 EV100=0 被当作缺失 | 缺失值使用 `None`，只有缺失才回退 lux index 300，零值正确映射到 474.9 |
| 3 | P2 | 扩展高 ISO 被误读为 65535 | 共享 SensitivityType / SOS / REI / ISOSpeed 解释，曝光和 EXIF 一致；写出恰为 65535 的 ISO 也包含扩展字段 |
| 4 | P2 | TIFF 私有字段及嵌套 EXIF 造成内存放大 | 仅读取实际需要的字段；经典 TIFF / BigTIFF、大小端及 Exif/SubIFD 使用有界遍历，拒绝循环、超大字段及超额目录 |
| 5 | P2 | 严格模型检查遗漏上采样 gain | 两项 gain 必须存在，检查原有 32 通道格式、一致性及最终浮点值有限性，缺失或损坏明确失败 |
| 6 | P2 | 解码后源 NEF 变化仍生成混合版本结果 | 解码前记录文件身份与哈希，读取后及正式发布前核验；变化时失败，不发布结果 |
| 7 | P2 | 空/不完整验收和过期 JPEG 哈希可能 PASS | 校验完整预期用例库存，拒绝重复/缺失/多余 ID，并重新计算当前 JPEG 哈希 |
| 8 | P2 | QNN 路径可打断 shell 引号 | Linux 使用独立 argv/cwd/env；WSL 必须使用 Bash 的参数经过正确引用 |
| 9 | P2 | 提取失败或目录切换失败后删除源镜像 | 三份脚本在错误时停止，保留镜像、日志和提取目录，支持显式 ROM 路径 |
| 10 | P3 | 全黑 RAW 在 AE 中溢出后索引报错 | 在迭代前以明确的无有效正亮度错误失败，正常 AE 算法保持原样 |
| 11 | P3 | HDR 小图在多核环境出现空条带 | 任务数与 worker 数受实际图像高度限制 |
| 12 | P3 | POSIX 硬链接成功、临时 unlink 失败后残留输出 | 发布后先登记归属再清理临时文件，失败时可以回滚本次输出 |
| 13 | P3 | 权重导出器导入 htpquant 的目录错误 | 使用 `decode/tools` |
| 14 | P3 | portable CUDA 测试被宿主 Python 补丁版本抢先阻断 | 测试显式设置捆绑 Python 的前提，生产版本约束保持原样 |

### RAW 依赖依据与更新方法

[LibRaw 修复 75ed2c1](https://github.com/LibRaw/LibRaw/commit/75ed2c12a35b765b3b6ad695cc1f044f19efe644) 对应 TALOS-2026-2331 / CVE-2026-21413；[LibRaw 0.22.1](https://github.com/LibRaw/LibRaw/releases/tag/0.22.1) 包含该修复。[rawpy 0.28.0 发布说明](https://github.com/letmaik/rawpy/releases/tag/v0.28.0) 指明更新至 LibRaw 0.22.2。本轮测试实际查询得到 rawpy 0.28.0、运行库与编译库均为 LibRaw 0.22.2。

`requirements-nef.txt`、`requirements-nef-lock.txt` 和 `packaging/windows/requirements-runtime.lock` 已同步。已有源码环境请重新运行 `setup_nef.ps1`，保持原 CPU/CUDA 选择。旧免安装包需要新 wheelhouse 重新构建；本次源码更新没有重新生成 Windows 包。

版本保护读取 `rawpy.libraw_version`，检查实际动态加载的 LibRaw；即使 Python 包或编译头较新，也不会接受实际运行的旧库。本轮没有执行恶意 RAW 内存破坏利用，也没有把本地桌面风险描述成已验证的远程代码执行。

### 元数据与输入一致性边界

元数据读取器的限制为单字段 64 KiB、累计字段值 1 MiB、128 个 IFD、单 IFD 4096 个字段、8 层子目录嵌套。它不加载图像或无关私有字段，RAW 像素仍交由 LibRaw。可选 EXIF 中不合法的字段记录为跳过；必需曝光数据错误会使该任务失败。

ISO 解释依据 [CIPA DC-X010-2017](https://www.cipa.jp/std/documents/e/DC-X010-2017.pdf) 和 [Exif 2.31](https://www.cipa.jp/std/documents/e/CIPA_DC-X008-Translation-2016-E.pdf)。无法解明的高 ISO 哨兵值不会被猜成 65535，也不会因解析错误静默改变测光。

输入一致性检查覆盖普通编辑、同步和替换：核对 device/inode/size/mtime/ctime 与解码前、发布前的 SHA-256，并覆盖预解码结果消费。它没有复制不可变快照，不声称能抵御恶意反复切换并恢复文件身份的攻击。额外的发布前完整哈希会增加一次源文件读取。

## 自动化验证

环境：Linux、Python 3.12.14、PyTorch 2.8.0+cpu、NumPy 2.2.6、rawpy 0.28.0 / LibRaw 0.22.2、tifffile 2025.10.16、Pillow 12.0.0。未使用 CUDA，也没有可用 Tk 显示会话。

执行：

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -m pytest tests -q -ra
```

结果：**705 passed，40 skipped，0 failed，36.01 秒**，共 745 个测试项。跳过原因是 33 项 Tk 显示、1 项 Windows batch launcher 和 6 项显式 CUDA 测试。原审计环境的 portable 测试失败已消除。

另外完成 82 个 Python 文件的 AST 解析、三份修改 shell 脚本的 `bash -n`、`git diff --check`，以及 portable 44 项源文件清单存在性与全部 `m9` Python 模块覆盖检查。

新增回归验证了源文件在解码、风格处理、EXIF、临时写入和预解码消费后发生变化；POSIX 链接后删除临时文件失败；空和截断的验收记录；JPEG 像素不变但文件字节被修改；实际权重 gain 缺失及非有限；带空格、撇号和 shell 元字符的 QNN 路径；提取失败与工作目录缺失；EV=0、高 ISO 边界、两种 TIFF 格式及字节序、私有元数据放大、黑图和 HDR 小图。

私有元数据回归使用约 28 KiB TIFF 中 1000 个字段指向同一 16 KiB 数据区；根 IFD 与嵌套 EXIF 两条路径的跟踪内存峰值均低于 1 MiB，避免原先约 20 MiB 的放大。

## 真实 RAW 与成像回归

使用 [rawpy v0.28.0 官方测试目录](https://github.com/letmaik/rawpy/tree/v0.28.0/test) 的两张公开 NEF。样片没有加入本仓库，也不替代用户机型的实际验收。

| 样片 | 相机 | native 解码尺寸 | 原片 SHA-256 |
|---|---|---|---|
| `iss030e122639.NEF` | NIKON D3S | 4284×2844 | `5922721d13f11795557d97fdeb0a60b900086c402bc82a848ff280d15b99ffd4` |
| `iss042e297200.NEF` | NIKON D4 | 4940×3292 | `b21e9752aaf8e678fe4d8138986bc9819aa89b7b969a28d43c619af3bd6d58c1` |

对照分为三种组合：原基线代码与原依赖、原基线代码与新依赖、修复后代码与新依赖。两张样片的相机、曝光、ISO、CCT、矩阵和尺寸保持一致；**同一新依赖下，基线代码与修复代码的线性 RGB、前端 RGB、矩阵及 AE 结果逐字节/逐值一致**。

升级 LibRaw 本身会改变少量线性解码值，不能宣称整个新环境与旧环境的输出完全一致：

| 样片 | 变化的线性 RGB 通道值数 / 总数 | 线性 RGB 最大绝对差 | 前端 RGB 最大绝对差 | 前端 RGB 平均绝对差 |
|---|---|---|---|---|
| D3S | 926 / 36,551,088 | 0.00965896 | 0.11341789 | 9.30×10⁻⁸ |
| D4 | 452 / 48,787,440 | 0.02954149 | 0.11506790 | 1.07×10⁻⁷ |

差值单位是浮点图像的 0–1 标度。最大局部差值不能用较小的平均差值替代；这些差异在基线代码切换到新依赖时已经出现，未通过额外调色抵消。

完整的 D3S 样片还实际执行 `native → tele → StyleTrans high → 54 个 colorfix 块 → LeicaFilter → JPEG/EXIF`，使用 CPU、original 分辨率，成功生成 4284×2844 JPEG 和处理报告。JPEG 可完整解码，含 600 字节 ICC 和 422 字节 EXIF；发布前处理耗时 41.7362 秒，此单次记录不是性能承诺。输出 SHA-256 为 `7b8c4987e3ee563a4e19748aa83bf0ad153f600d16b4bacc9f68d87cdc28d965`。

StyleTrans 的完整真实 low/high 权重另用同一 32×32 输入与原实现比较，两个模型不同输出值数和最大字节差均为 0；严格加载 low/high/colorfix 成功。

## 尚未完成的环境验收

- Windows GUI、WSL、QAIRT 实际模拟器和 CUDA 没有在本轮执行；QNN 路径测试使用可控的本地 runner 和生成的 Bash 命令。
- 没有重新制作 Windows portable 包，也没有执行第二台电脑离线验收。
- 没有使用用户原有 Z7 II / Z6 III 样片或 Adobe DNG Converter；旧文档中的实拍结果仍是其当时版本的记录。
- 两张公开 NEF 的通过不能推广为所有机型、压缩格式或任意损坏文件都已验证。

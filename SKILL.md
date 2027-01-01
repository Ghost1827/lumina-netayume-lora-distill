---
name: lumina-netayume-lora-distill
description: 面向 Lumina-Image 2.0 / NetaYume v4（DiT + Gemma-2-2B）的角色 LoRA 训练与跨架构概念蒸馏全流程指南。沉淀 6 炉全毕业实测的 8 条黄金铁律：零正则动作蒸馏、OpenPose 极值顶点与反手后撑构图、严格所见即所得自然语言打标、满血 dim/alpha、无损 .alpha 1.0 校准、零网盘隐私加密传 Colab、防视角倒转/防过烤推理基线，并附可直接运行的打包/校验/校准脚本与 Colab L4 模板。触发场景：训练 NetaYume v4 或 Lumina 2.0 角色/概念 LoRA、从 SDXL/Illustrious 蒸馏稀缺姿势或材质概念到 Lumina 2.0、把 LoRA 最佳权重无损校准到 1.0、Colab L4 跑 sd-scripts sd3 分支。
---

# Lumina-Image 2.0 / NetaYume v4 角色训练与概念蒸馏流水线

> 适用底座：**Lumina-Image 2.0 / NetaYume v4**（DiT 架构 + `Gemma-2-2B` 文本编码器，原生 `bf16`）
>
> 核心目标：把任意二次元角色身份，或 **Lumina 2.0 原生生态稀缺的姿势 / 服装 / 材质 / 互动概念**，稳定炼成 **原生权重 `1.00` 即插即用、零抢脸、零过烤、全分辨率经得起细查** 的高质量 LoRA。

---

## 一、为什么 Lumina 2.0 / NetaYume v4 必须用新打法（与 SDXL 的根本差异）

| 维度 | SDXL / Illustrious | Lumina-Image 2.0 / NetaYume v4 |
|---|---|---|
| 架构与精度 | UNet + 双 CLIP（`fp16` 可训） | **DiT + Gemma-2-2B**（训练强依赖 **`bf16`**，T4 不支持，必须 L4 / A100 / 30系+） |
| 训练脚本 | `kohya-ss/sd-scripts` `main` / `sdxl_train_network.py` | **`sd-scripts` `sd3` 分支** + **`lumina_train_network.py`** |
| 打标语言 | Danbooru 逗号短 tag | **自然语言完整英文句子**（Gemma-2-2B 逐字理解空间、衣物与手位） |
| 推理前缀 | 无 | **正负向均必须加系统前缀**：`You are an assistant designed to generate anime images based on textual prompts. <Prompt Start> ` |
| 推理节点基线 | `CLIPSetLastLayer(-2)` + `dpmpp_2m / karras` | `ModelSamplingAuraFlow(shift=6.0)` + **`LoraLoaderModelOnly`** + `res_multistep / linear_quadratic` + `CFG 4.5` |

---

## 二、两条赛道总览：角色 LoRA vs 跨架构概念蒸馏

```text
赛道 A（角色 LoRA）
  20~30 张多角度/多服饰角色母图 → WYSIWYG 英文自然句打标 → Colab L4 (16/16, ~900~1200 步)
  → 实测甜点权重 k → 无损 .alpha × k 校准为 1.00 毕业版

赛道 B（跨架构概念蒸馏：SDXL/WAI 教师 → Lumina 2.0 学生）
  用 SDXL/Illustrious（或已有 LoRA + OpenPose ControlNet）定向抽卡 → 人工全分辨率严选 25~45 张零瑕疵多角色母图
  → 逐张 WYSIWYG 纠偏打标 → 打包到 ZIP 根目录（零正则！）→ 加密直传 Colab 临时盘 /content/
  → Colab L4 (16/16 或 32/32, 920~1560 步, 10 epochs) → 仅存 .safetensors 到网盘并自动关机
  → 本机全字节校验 + 叠加角色 1.0cal 多角度全分辨率验收 → 达标即毕业（必要时做 .alpha 1.0 校准）
```

---

## 三、经过 6 炉实测验证的 8 条黄金铁律

### 铁律 1：满血倍率律（`NETWORK_ALPHA = NETWORK_DIM`）
- **服装 / 角色 / 常规概念**：`dim = 16, alpha = 16`
- **复杂空间拓扑 / 透明折射材质 / 极限人体力学大弓**：`dim = 32, alpha = 32`
- **避坑**：不要沿用 SDXL 时代习惯写成 `alpha = dim / 2`（如 `32/16`），在 Lumina 2.0 上会导致有效倍率腰斩，推理端被迫拉高权重到 `1.3+`，进而引发画风发硬或抢角色特征。

### 铁律 2：严禁 `is_reg=true` 同姿反动作稀释律（核心踩坑铁证）
- `kohya-ss/sd-scripts` 一旦检测到数据集里存在 `is_reg = true`，会强制 **1:1 步数翻倍** 并以 `prior_loss_weight = 1.0` 参与反向传播。
- 如果你拿「同一姿势但**没有执行目标动作**的图」当正则集，等于每训练 1 步目标动作，就立刻用同等梯度强迫模型**撤销这个动作**——实测会导致动作位置漂移、幅度缩水甚至 0% 命中。
- **正确做法**：纯概念/动作蒸馏**彻底禁用正则集（0 reg images）**，改用 **100% 纯净目标母图 + 多角色/多服饰/多场景多样性** 来天然防过拟合，配合精确 WYSIWYG 打标锁定触发词边界。

### 铁律 3：严格所见即所得（WYSIWYG）自然语言打标律
- **严禁模板批量复制粘贴！** Gemma-2-2B 对文字描述极度敏感：
  - 如果图里手其实**拉着裙摆**，但 caption 模板写成了 `arms hanging at sides`，模型会把「裙摆被拉起」错误绑定到空手动作里，甚至在推理时生成多余残影手。
  - 如果图里上衣**并未掀起**，但 caption 写了 `shirt lifted exposing breasts`，会直接污染概念的衣物解耦能力。
  - 背景、光影、衣着、是否扶她/动作方向（向左 `(` 或向右 `)`）必须**逐张肉眼核对实图**后修正 caption。
- **多角色去偏原则**：概念蒸馏母图必须覆盖多种发色、瞳色、发型、衣着和背景（至少 10+ 种视觉组合），并在每张 caption 里显式写出该母图的发色/瞳色/服装/背景，让模型把「不变的动作/材质」干净地压缩进唯一触发词（如 `my_concept_trigger`），绝不抢目标角色的脸。

### 铁律 4：稀有极限姿势的 OpenPose 极值顶点 + 反手后撑律
当教师模型（SDXL/Illustrious）对某种极限人体姿态有强反向先验（例如动漫先验习惯把弯腰画成「收胯撅臀」，而不是「挺胯大弓 `(` / `)`」）时：
1. **骨架几何硬约束**：在 OpenPose 骨架图里强制让 **`x_hip > max(x_shoulder, x_knee)`**（以朝右凸的 `)` 为例；朝左凸的 `(` 则严格反向），把盆骨顶出整条人体中轴线的最前极值点。
2. **双臂后置锚定**：将双臂明确放到躯干后方（撑墙、撑桌、抓栏杆或背后垂手攥拳），防止模型顺势翻回前倾弯腰。
3. **优先站姿而非跪姿**：SDXL 动漫先验在跪姿上极易将骨架翻成趴跪四足姿势；站姿靠墙或开放空间出金率远高于跪姿，且全身连贯度更稳定。

### 铁律 5：步数甜点与防过烤区间
- **母图规模**：20 ~ 46 张 **零瑕疵** 母图（宁缺毋滥！1 张错手/错位/脏背景母图会污染整炉 LoRA）。
- **总步数甜点**：**`920 ~ 1,560` 步**（通过调整 `NUM_REPEATS` 使 `图片数 × NUM_REPEATS × MAX_EPOCHS` 落在此区间，`MAX_EPOCHS = 10`，每 2 epoch 存 1 档：`ep02 / ep04 / ep06 / ep08 / ep10`）。
- **耗时参考（Colab L4 24GB, `bf16`）**：约 **75 ~ 130 分钟**，消耗约 **3 ~ 5 CU**。
- **验收判据**：同种子对比 `ep08` 与 `ep10`——若两档构图几乎一致且 `ep10` 轮廓光影更利落、无颗粒噪点，说明已稳态收敛，直接锁定 `ep10`；若 `ep10` 开始轻微偏硬或抢脸，回退取 `ep08`。

### 铁律 6：无损 `.alpha` 1.0 校准律（免重训把甜点变成 `1.00`）
- 很多时候炼出来的角色或概念 LoRA 在 `strength = 0.75` 或 `0.80` 时表现最自然，但挂 `1.00` 会略冲。
- 无需重新训练！对于标准 LoRA 权重（`lora_down.weight` + `lora_up.weight` + `alpha`），推理缩放因子为 $\frac{\alpha}{r} \times \text{strength}$。把权重文件里每一个 `*.alpha` 标量张量无损乘以 $k$（例如 `0.75`），即可把原版 `0.75` 的数学效果**比特级等价地**固化到校准版的 **`1.00`**！
- 直接调用本 Skill 附带的 `scripts/calibrate_lora_1_0.py` 一键完成并自动做全字节校验。

### 铁律 7：推理端四大稳定律（角色主权 / 视角防倒转 / 教师防过烤 / 细线柔光与轻 Hires）
1. **角色主权 vs 器官先验让步律**：
   - 叠**服装 / 材质 / 通用姿势**概念时，角色 `1.0cal` 稳锁 **`0.95 ~ 1.00`**，概念稳锁 **`0.95 ~ 1.00`**。
   - 唯有叠**强改写角色原有器官姿态**的概念（例如给带翘尾的猫娘叠自尾互动概念）时，将带尾角色 `1.0cal` 礼让至 **`0.65 ~ 0.75`** 并加负向 `two tails, multiple tails`，既保住人脸识别度又能交出器官几何控制权。
2. **单人低仰角防视角倒转律**：
   - Lumina 2.0 看到 `first-person POV` 会强烈激活「画面外第二人」先验，导致单人低仰角构图出错。
   - 单人镜头改写：`completely solo in the room, dramatic low-angle worm's-eye view from the floor`，显式锚定主体身体归属。
3. **自然暖调肤色律 + SDXL 教师防过烤律**：
   - 肤色避免写 `pale milky white skin` + 负向 `dark skin, heavy shadows`（容易洗成死白吸血鬼肌）；改用 `clean skin, warm healthy fair skin, soft rosy shading` + 负向 `pale skin, ghostly pale, washed out`。
   - 用 SDXL/WAI 产出蒸馏母图时：`dpmpp_2m / karras`、`CFG 5.0–5.5`、`CLIPSetLastLayer(-2)`、**负向总长度严控 `≤ 65 tokens`**（防止撑爆 SDXL 75-token 负向 CLIP 分块触发橘脸/毒绿过烤），且严禁使用 `14 步` 短 Hires。
4. **细线轻厚涂柔光画风 + NetaYume 轻 Hires 精修律（根治粗黑赛璐璐与塑料眼）**：
   - 蒸馏训练打标常用 `crisp clean anime lineart` 来统一线条，但**推理出图时切忌直接照抄这句**，否则在 NetaYume v4 单步直出上会逼出粗黑外轮廓、硬边赛璐璐与简化塑料眼。
   - 正向改写：`delicate thin lineart, soft luminous semi-painterly anime illustration, highly detailed jewel-like glossy eyes with intricate sparkling iris reflections, soft rosy painterly shading, soft atmospheric bloom`；
   - 负向补齐：`thick outlines, bold black lines, flat cel shading, plastic skin, simple eyes, two tails, multiple tails`；
   - 追求画集级琉璃眼与发丝质感时，在一阶段 `832×1216`（24 步）后叠一段 **`ImageScale(1152×1680, lanczos) → VAEEncode → KSampler(steps=16, cfg=4.2, denoise=0.36, res_multistep/linear_quadratic)`** 轻 Hires 精修，可彻底消除粗糙描边并显著提升眼部通透细节。

### 铁律 8：零网盘隐私加密传包 + 根目录打包律
- **严禁把敏感/私密训练母图传进 Google Drive 或公开网盘！**
- 推荐流程：
  1. 本机用 `scripts/pack_dataset_root.py --colab <src_dir> <out_zip>`（或先用 `--colab --check-only <src_dir>` 预检）将严格小写的 `*.png` + `*.txt`（`>= 16` 组、stem 严格 1:1、无同 stem 歧义与孤立标注）**直接打在 ZIP 根目录**（不要套一层子文件夹，避免 Colab 解压后读空），同时校验 `testzip()`、条目唯一性并计算 `SHA-256`。通用打包场景仍可省略 `--colab` 兼容合法 JPG/JPEG/WebP。
  2. 用 AES-256-CTR 本地临时加密 + 一次性短隧道（限制 `aria2c -x 2 -s 2 -k 2M` 避免免费隧道多路限速断块）直传至 Colab 临时盘 `/content/`，**先解密到临时文件并通过 `sha256sum -c -` 校验，通过后才原子 `mv` 成正式 `.zip`**（失败自动删除残包）。
  3. 训练全程仅把生成的 `.safetensors` 权重和 `run_summary.txt` 写入 Google Drive，训练完自动执行 `runtime.unassign()` 关机省算力，临时盘数据集随实例销毁不留痕迹。

---

## 四、迭代与升级铁律（R1 → R2 / R3）

- **何时升级**：当已毕业的 R1 某个新大类视角/姿势（例如训练集全是背姿，但你想补正仰姿）泛化不够深时，启动新版本迭代。
- **严禁 `--network_weights` 续训**：在旧权重上用新数据续训极易触发灾难性遗忘（老姿势崩坏）或对旧图二次过烤。
- **正确姿势**：永远**从底座 `NetaYume v4` 全新从头训练**，把「旧版精选母图 + 新角度零瑕疵母图」合并成一个干净数据集，保持总步数仍在 `920 ~ 1,560` 甜点区间。

---

## 五、全分辨率验收与文件校验规范

1. **权重下载必做全字节偏移校验**：
   大文件下载（尤其是代理环境）极易只下完前几十 MB 就静默截断，不能只看扩展名或文件存在。运行 `scripts/verify_safetensors.py`，确认：
   $$\text{file\_size} \ge 8 + \text{header\_len} + \max(\text{data\_offsets}[1])$$
2. **严禁仅凭缩略图/拼图判通过**：
   每炉至少跑 4 个覆盖核心角度/服饰/组合的评测样本（同种子对比 `ep08` 与 `ep10`），**必须逐张全分辨率原图核验**：人脸还原度、手指数与关节自然度、关键解剖/拓扑连贯度、有无多余肢体/残影、肤色是否健康自然。

---

## 六、配套脚本与参考文件

- **`scripts/pack_dataset_root.py`**：校验图文 1:1 配对、打包到 ZIP 根目录、自检 `testzip()` + 唯一条目并输出 SHA-256；支持 `--colab` 严格预检（仅小写 `.png/.txt`、`>= 16` 组、拦截孤立标注/同 stem 歧义）与 `--check-only` / `--verify-zip`。
- **`scripts/verify_safetensors.py`**：全字节偏移完整性校验 + 打印张量数、`ss_steps`、`ss_epoch`、`ss_network_dim/alpha`。
- **`scripts/calibrate_lora_1_0.py`**：将 LoRA 所有 `*.alpha` 标量无损缩放 `× scale`，把甜点权重固化到原生 `1.00`。
- **`references/colab_lumina_l4_template.md`**：Colab L4 一键炼丹单元格模板（含免登录 `unsloth/gemma-2-2b` 分词器补丁与自动关机）。

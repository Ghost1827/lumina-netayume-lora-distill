# lumina-netayume-lora-distill

面向 **Lumina-Image 2.0 / NetaYume v4（DiT + Gemma-2-2B）** 的角色 LoRA 训练与跨架构概念蒸馏 Agent Skill。

本仓库沉淀自 6 炉端到端实测毕业（2 个角色 LoRA + 4 个跨架构蒸馏概念 LoRA）的完整工程经验，包含可直接复用的 8 条实证铁律、避坑清单、Colab L4 `bf16` 训练模板与 3 个开箱即用的 Python 校验/打包/无损校准工具。

## 核心亮点

- **零正则动作蒸馏律**：规避 `kohya-ss/sd-scripts` 中 `is_reg=true` 1:1 步数翻倍与反向梯度稀释陷阱，将概念命中率从 0% 拉升至 100%。
- **OpenPose 极值顶点 + 反手后撑构图法**：突破 SDXL/动漫先验对稀有极限姿态（如前顶大弓）的反向压制，高出金率产出跨架构蒸馏母图。
- **严格 WYSIWYG 自然语言打标**：适配 Gemma-2-2B 语义编码器的逐图纠偏原则，杜绝残影手与衣物绑定污染。
- **无损 `.alpha` 1.0 校准脚本**：无需重训，将甜点权重（如 `0.75` / `0.80`）数学等价固化为原生 `1.00`。
- **细线轻厚涂柔光 + 轻 Hires 精修律**：规避 `crisp clean anime lineart` 引发的粗黑赛璐璐与塑料眼，以 `1152×1680 / denoise 0.36` 二阶段精修拉出画集级琉璃眼质感。
- **零网盘隐私加密直传方案**：训练集不落地网盘，直写 Colab 临时盘 `/content/` 并做原子 SHA-256 校验，仅产出权重归档并自动关机。

## 目录结构

```text
lumina-netayume-lora-distill/
├── SKILL.md                              # Agent Skill 主文档（完整方法论与 8 条黄金铁律）
├── README.md                             # 仓库简介与安装说明
├── references/
│   └── colab_lumina_l4_template.md       # Colab L4 (bf16) 训练单元模板（含免登录 Gemma-2 分词器补丁）
├── scripts/
│   ├── pack_dataset_root.py              # 1:1 图文配对预检 + ZIP 根目录打包 + SHA-256 校验（支持 --colab 严格模式）
│   ├── verify_safetensors.py             # safetensors 全字节偏移完整性与训练元数据核验
│   └── calibrate_lora_1_0.py             # 无损 .alpha 缩放脚本（甜点权重一键固化为 1.00）
└── tests/
    └── test_pack_dataset_root.py         # 本地无 GPU 数据集预检与打包回归测试
```

## 快速安装为 Agent Skill

将本仓库克隆或复制到你的本地 Agent Skills 目录即可自动被识别加载：

```bash
# Antigravity / Gemini Agent
git clone https://github.com/Ghost1827/lumina-netayume-lora-distill.git \
  ~/.gemini/config/skills/lumina-netayume-lora-distill
```

## 常用脚本示例

```bash
# 1a. 上传 Colab 前严格预检并打包（推荐：强制仅小写 .png/.txt、>=16 组、严格 1:1 无孤立/重名/重复 ZIP 条目）
python scripts/pack_dataset_root.py --colab ./raw_dataset ./dataset_my_concept.zip

# 1b. 仅执行 Colab 本地预检（不产出 ZIP、不消耗 GPU）
python scripts/pack_dataset_root.py --colab --check-only ./raw_dataset

# 1c. 通用打包模式（兼容合法 .jpg/.jpeg/.webp，不做隐式格式转换，仍拦截同 stem 冲突与缺/空标注）
python scripts/pack_dataset_root.py ./raw_dataset ./dataset_general.zip

# 2. 校验下载的 .safetensors 是否完整（防静默截断）
python scripts/verify_safetensors.py ./my_concept_netayume_v4.safetensors

# 3. 将甜点权重 0.75 无损固化为原生 1.00
python scripts/calibrate_lora_1_0.py \
  --in ./my_char_ep08.safetensors \
  --out ./my_char_ep08_1.0cal.safetensors \
  --scale 0.75

# 4. 运行本地无 GPU 回归测试
python -m unittest discover -s tests -v
```

## License

MIT

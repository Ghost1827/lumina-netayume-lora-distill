# Colab L4 (`bf16`) Lumina-Image 2.0 / NetaYume v4 训练参考模板

> - 硬件要求：**NVIDIA L4 (24GB)** 或 **A100 (40GB/80GB)**，必须支持 `bf16`（T4 不可用）。
> - 隐私原则：数据集仅存于 Colab 临时盘 `/content/dataset/`，**绝不写入 Google Drive**；Google Drive 仅保存最终产出的 `.safetensors` 与 `run_summary.txt`。
> - 上传前本地预检：务必先用 `python scripts/pack_dataset_root.py --colab <src_dir> <out_zip>`（或先 `--colab --check-only <src_dir>`）确保根目录仅含小写 `.png` / `.txt`、至少 16 组、stem 严格 1:1 且无重复条目，避免白耗 Colab GPU 额度。
> - 本模板所有命令行参数与补丁路径均经 6 炉 Colab L4 端到端实测验证。

---

## Cell 0：从本地安全接收加密数据集（可选但强烈推荐）

通过本地 AES-256-CTR 加密 + 临时隧道传输时，务必遵守两条防损坏铁律：
1. 限制并发线程：`aria2c -x 2 -s 2 -k 2M`（避免免费隧道高并发分片限流导致尾部错字节）。
2. **原子校验后落盘**：先解密到 `/content/_t.dec`，用 `sha256sum -c -` 校验通过后再 `mv` 到 `/content/dataset_<CONCEPT_NAME>.zip`，失败立刻删除残包防止 `BadZipFile`。

```bash
# 接收端原子落盘骨架（由本地发送端注入一次性 URL / KEY / IV / SHA256）
aria2c -x 2 -s 2 -k 2M --allow-overwrite=true -d /content -o _t.enc "$TUNNEL_URL"
openssl enc -d -aes-256-ctr -K "$HEX_KEY" -iv "$HEX_IV" -in /content/_t.enc -out /content/_t.dec
rm -f /content/_t.enc
if echo "$EXPECTED_SHA256  /content/_t.dec" | sha256sum -c -; then
  mv -f /content/_t.dec "/content/dataset_${CONCEPT_NAME}.zip"
else
  rm -f /content/_t.dec
  echo "❌ SHA-256 校验失败，已自动清理损坏残包，请重传！"
  exit 1
fi
```

---

## Cell 1：参数配置 + 检查 `bf16` GPU + 挂载 Drive（仅存权重）

```python
import os, sys, time, shutil, zipfile, traceback
from pathlib import Path
import torch
from google.colab import drive, runtime

# -------- 按需修改这里 --------
CONCEPT_NAME     = "my_concept"          # 英文短名，用作输出目录与文件名前缀
DATASET_ZIP_PATH = f"/content/dataset_{CONCEPT_NAME}.zip"
NETWORK_DIM      = 32                    # 服装/角色用 16/16；复杂空间拓扑/材质/大弓用 32/32
NETWORK_ALPHA    = 32                    # 满血倍率：ALPHA == DIM
NUM_REPEATS      = 4                     # 使 图片数 × NUM_REPEATS × MAX_EPOCHS 落在 920~1560 步
MAX_EPOCHS       = 10                    # 每 2 epoch 存 1 档
LEARNING_RATE    = "1e-4"                # 默认 1e-4 最稳
AUTO_SHUTDOWN    = True                  # 跑完 os.sync() + sleep(8) 后自动 runtime.unassign()
# ------------------------------

RUN_T0 = time.time()
assert torch.cuda.is_available(), "❌ 未检测到 GPU，请切换为 L4 或 A100"
gpu_name = torch.cuda.get_device_name(0)
assert torch.cuda.is_bf16_supported(), f"❌ 当前 GPU ({gpu_name}) 不支持 bf16，请换 L4/A100"
print(f"✅ GPU 就绪: {gpu_name}")

drive.mount("/content/drive")
DRIVE_OUT = Path(f"/content/drive/MyDrive/netayume_concept_out/{CONCEPT_NAME}")
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
SUMMARY_FILE = DRIVE_OUT / "run_summary.txt"

def log_summary(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(SUMMARY_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def safe_shutdown(reason: str):
    shutil.rmtree("/content/dataset", ignore_errors=True)
    elapsed_min = (time.time() - RUN_T0) / 60.0
    log_summary(f"SHUTDOWN ({reason}) | total_elapsed={elapsed_min:.1f} min")
    try:
        os.sync()
    except Exception:
        pass
    time.sleep(8)  # 等待 Drive FUSE 将最后一份 .safetensors 刷盘完成
    if AUTO_SHUTDOWN:
        runtime.unassign()

SUMMARY_FILE.write_text("", encoding="utf-8")
log_summary(f"START Lumina 2.0 Distillation [{CONCEPT_NAME}] dim={NETWORK_DIM}/{NETWORK_ALPHA} on {gpu_name}")

DS_DIR = Path(f"/content/dataset/{CONCEPT_NAME}")
shutil.rmtree(DS_DIR, ignore_errors=True)
DS_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(DATASET_ZIP_PATH, "r") as zf:
    zip_names = zf.namelist()
    assert len(zip_names) == len(set(zip_names)), "❌ ZIP 根目录存在重复条目（请先用 --colab 重新打包）"
    assert not any("/" in n or "\\" in n for n in zip_names), "❌ ZIP 含嵌套子目录（请打在根目录）"
    zf.extractall(DS_DIR)

all_files = sorted(p for p in DS_DIR.iterdir() if p.is_file())
pngs = [p for p in all_files if p.suffix == ".png"]
txts = [p for p in all_files if p.suffix == ".txt"]
other_imgs = [p.name for p in all_files if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and p.suffix != ".png"]
upper_txts = [p.name for p in all_files if p.suffix.lower() == ".txt" and p.suffix != ".txt"]
png_stems = {p.stem for p in pngs}
txt_stems = {p.stem for p in txts}
missing_txt = sorted(f"{s}.png" for s in (png_stems - txt_stems))
orphan_txt = sorted(f"{s}.txt" for s in (txt_stems - png_stems))
empty_txt = [p.name for p in txts if not p.read_text(encoding="utf-8-sig").strip()]
assert (
    len(pngs) >= 16
    and not other_imgs
    and not upper_txts
    and not missing_txt
    and not orphan_txt
    and not empty_txt
), (
    f"❌ 根目录数据集校验失败: png={len(pngs)}, txt={len(txts)}, "
    f"非小写PNG={other_imgs[:5]}, 非小写TXT={upper_txts[:5]}, "
    f"缺标注={missing_txt[:5]}, 孤立TXT={orphan_txt[:5]}, 空标注={empty_txt[:5]}"
    "（请先本地运行 python scripts/pack_dataset_root.py --colab <src_dir> <out_zip> 预检打包）"
)
log_summary(f"✅ 临时盘数据集就绪: 主集 {len(pngs)} 组（严格 1:1，零正则），目标总步数 = {len(pngs) * NUM_REPEATS * MAX_EPOCHS}")
```

---

## Cell 2：安装 `sd-scripts` (`sd3` 分支) + 免登录 `unsloth/gemma-2-2b` 补丁 + 子进程拉取权重

> **两处关键实测坑**：
> 1. `google/gemma-2-2b` 是 gated repo，需将 `/content/sd-scripts/library/strategy_lumina.py` 中的 `google/gemma-2-2b` 替换为 `unsloth/gemma-2-2b`（词表 100% 一致，免 HF 登录）。
> 2. `pip install -U huggingface_hub` 后在同一 Colab 进程里直接 `import huggingface_hub` 容易触发热加载 `ImportError`，务必用独立子进程拉取模型权重。

```python
import subprocess
from pathlib import Path

try:
    if not Path("/content/sd-scripts").exists():
        subprocess.run(
            ["git", "clone", "-b", "sd3", "--depth", "1", "https://github.com/kohya-ss/sd-scripts", "/content/sd-scripts"],
            check=True,
        )
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "accelerate", "transformers", "diffusers", "safetensors", "bitsandbytes",
        "einops", "toml", "sentencepiece", "protobuf", "huggingface_hub", "imagesize", "voluptuous",
    ], check=True)

    # 免登录 Gemma-2-2B 分词器补丁（注意路径是 library/strategy_lumina.py）
    strat = Path("/content/sd-scripts/library/strategy_lumina.py")
    strat.write_text(strat.read_text(encoding="utf-8").replace("google/gemma-2-2b", "unsloth/gemma-2-2b"), encoding="utf-8")
    log_summary("✅ sd-scripts + unsloth/gemma-2-2b 补丁就绪")

    # 独立子进程拉取底座权重，避免升级 huggingface_hub 后同进程热加载冲突
    dl_script = """
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
MODEL_DIR = Path('/content/models')
MODEL_DIR.mkdir(parents=True, exist_ok=True)
api = HfApi()
repack_files = api.list_repo_files('Comfy-Org/Lumina_Image_2.0_Repackaged')
gemma_file = next(f for f in repack_files if 'gemma_2_2b' in f and f.endswith('.safetensors'))
ae_file = next(f for f in repack_files if f.endswith('ae.safetensors'))
GEMMA_PATH = hf_hub_download('Comfy-Org/Lumina_Image_2.0_Repackaged', gemma_file, local_dir=str(MODEL_DIR))
AE_PATH = hf_hub_download('Comfy-Org/Lumina_Image_2.0_Repackaged', ae_file, local_dir=str(MODEL_DIR))
ny_files = api.list_repo_files('duongve/NetaYume-Lumina-Image-2.0')
dit_file = next(
    f for f in ny_files
    if 'v4' in f.lower() and f.endswith('.safetensors')
    and 'all_in_one' not in f.lower() and 'vae' not in f.lower() and 'gemma' not in f.lower()
)
DIT_PATH = hf_hub_download('duongve/NetaYume-Lumina-Image-2.0', dit_file, local_dir=str(MODEL_DIR))
Path('/content/model_paths.txt').write_text(f'{DIT_PATH}\\n{GEMMA_PATH}\\n{AE_PATH}\\n', encoding='utf-8')
print('DL_OK:', Path(DIT_PATH).name)
"""
    subprocess.run([sys.executable, "-c", dl_script], check=True)
    DIT_PATH = Path("/content/model_paths.txt").read_text(encoding="utf-8").strip().splitlines()[0]
    log_summary(f"✅ NetaYume v4 底座权重就绪: {Path(DIT_PATH).name}")
except Exception as e:
    log_summary(f"❌ Cell 2 失败: {e}\n" + traceback.format_exc())
    safe_shutdown("CELL2_FAILED")
    raise
```

---

## Cell 3：零正则配置 + 启动 `lumina_train_network.py`（L4 24GB 稳态防 OOM）

```python
import subprocess
from pathlib import Path

try:
    t_tr0 = time.time()
    DIT_PATH, GEMMA_PATH, AE_PATH = Path("/content/model_paths.txt").read_text(encoding="utf-8").strip().splitlines()
    out_name = f"{CONCEPT_NAME}_netayume_v4"

    # 铁律 2：纯概念/动作蒸馏严禁配置 is_reg=true 反向稀释集
    toml_text = f"""[general]
shuffle_caption = false
caption_extension = ".txt"
keep_tokens = 1

[[datasets]]
resolution = [1024, 1024]
batch_size = 1
enable_bucket = true
min_bucket_reso = 512
max_bucket_reso = 1536
bucket_reso_steps = 64

  [[datasets.subsets]]
  image_dir = "/content/dataset/{CONCEPT_NAME}"
  num_repeats = {NUM_REPEATS}
"""
    Path("/content/dataset_config.toml").write_text(toml_text, encoding="utf-8")

    cmd = [
        "accelerate", "launch", "--num_cpu_threads_per_process", "2",
        "/content/sd-scripts/lumina_train_network.py",
        f"--pretrained_model_name_or_path={DIT_PATH}",
        f"--gemma2={GEMMA_PATH}",
        f"--ae={AE_PATH}",
        "--dataset_config=/content/dataset_config.toml",
        f"--output_dir={DRIVE_OUT}",
        f"--output_name={out_name}",
        "--save_model_as=safetensors",
        "--network_module=networks.lora_lumina",
        f"--network_dim={NETWORK_DIM}",
        f"--network_alpha={NETWORK_ALPHA}",
        "--optimizer_type=AdamW8bit",
        f"--learning_rate={LEARNING_RATE}",
        "--lr_scheduler=cosine",
        "--lr_warmup_steps=100",
        "--mixed_precision=bf16",
        "--save_precision=bf16",
        "--timestep_sampling=nextdit_shift",
        "--discrete_flow_shift=6.0",
        "--system_prompt=You are an assistant designed to generate anime images based on textual prompts.",
        "--gradient_checkpointing",
        "--cache_latents",
        "--cache_latents_to_disk",
        "--cache_text_encoder_outputs",
        "--cache_text_encoder_outputs_to_disk",
        f"--max_train_epochs={MAX_EPOCHS}",
        "--save_every_n_epochs=2",
        "--blocks_to_swap=4",
        "--seed=2026",
    ]
    log_summary(f"🚀 开始训练 {out_name} (dim={NETWORK_DIM}/{NETWORK_ALPHA}, {MAX_EPOCHS} epochs)...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
    rc = proc.wait()
    assert rc == 0, f"训练退出码异常 rc={rc}"

    ckpts = sorted(DRIVE_OUT.glob(f"{out_name}*.safetensors"))
    ckpt_info = ", ".join(f"{p.name} ({p.stat().st_size / 1048576:.1f}MB)" for p in ckpts)
    log_summary(f"🎉 蒸馏完成 ({(time.time() - t_tr0) / 60:.1f} min)！产出 {len(ckpts)} 档: {ckpt_info}")
finally:
    if Path(DATASET_ZIP_PATH).exists():
        Path(DATASET_ZIP_PATH).unlink()
    safe_shutdown("ALL_DONE")
```

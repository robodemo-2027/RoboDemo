# Train RoboDemo

This release includes training for Full50, C15, C30, C45, C15-wo and
Refreward, together with data preparation, task splits and checkpoint tools.
The policy trainers use endpoint-aligned TBPTT, separate intent/progress
fast states, frozen semantic/motion encoders and the corresponding optimizer
parameter groups.

## Environment

Use Linux, Python 3.10, PyTorch 2.6.0 and CUDA 12.4:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
pip install -r environments/requirements-evaluation.txt
pip install -r environments/requirements-training.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Alternatively, load the [evaluation image](https://huggingface.co/mxk1998/RoboDemo-Docker)
and extend it with the supplied training recipe:

```bash
docker build -f environments/Dockerfile.training \
  --build-arg BASE_IMAGE=robodemo-evaluation:cu124 \
  -t robodemo-training:cu124 .
```

Mount the repository and downloaded assets when opening the container:

```bash
docker run --rm -it --gpus '"device=0"' --shm-size=16g \
  -v "$PWD:/workspace/RoboDemo" -v "$ROBODEMO_ASSETS:/assets" \
  -e ROBODEMO_ASSETS=/assets -e CUDA_VISIBLE_DEVICES=0 \
  robodemo-training:cu124 bash
```

Set `ROBODEMO_ASSETS` to the host asset directory before this command.
Inside the container, source `training/env.example.sh` and run data
preparation there so manifest paths refer to `/assets`.

The training Dockerfile is a build recipe; a separate training image has not
been published or GPU-tested. The existing evaluation image is unchanged.

## Data And Model Assets

Download large files directly on the training machine:

```bash
export ROBODEMO_ASSETS=/data/robodemo
python training/download_assets.py --root "$ROBODEMO_ASSETS" \
  --only dataset policy-backbone policy-qwen policy-vjepa
source training/env.example.sh
```

The downloader selects the versions in `training/assets.json`.
The [Imitator Game benchmark](https://imitator-game.github.io/) supplies the
human demonstrations, robot episodes and task definitions. Task splits and
the training language descriptions are included in `training/splits/`.
The temporal encoder source is already included in `vendor/vjepa2`.
Training uses recorded episodes and does not require starting a simulator.

The original-format V-JEPA2 mirror requires upstream access approval.
Meta also provides the same temporal checkpoint publicly:

```bash
mkdir -p "$ROBODEMO_ASSETS/models/vjepa2"
curl -fL https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt \
  -o "$ROBODEMO_ASSETS/models/vjepa2/vjepa2-ac-vitg.pt"
```

If using that URL, omit `policy-vjepa` from the downloader command.
Frozen encoder features are computed from the source media; no private
feature archive or new GPT annotation calls are required.

## Prepare All Five Corpora

```bash
CUDA_VISIBLE_DEVICES="" python training/prepare_data.py \
  --data-root "$ROBODEMO_DATA_ROOT" --output prepared
```

This builds reference assignments, normalization statistics, exact task
subsets and the C15-wo robot-reference mapping.

| Model | Training tasks | Robot episodes | Schedule horizon | Released step |
| --- | ---: | ---: | ---: | ---: |
| Full50 | 50 | 10,000 | 300,000 | 240,000 |
| C15 | 15 | 3,000 | 100,000 | 90,000 |
| C30 | 30 | 6,000 | 200,000 | 160,000 |
| C45 | 45 | 9,000 | 300,000 | 260,000 |
| C15-wo | 15 | 3,000 | 100,000 | 100,000 |

Each task contributes four levels with 50 robot episodes per level.
The released step is not necessarily the schedule horizon.

Check a configuration and all its local assets before launching:

```bash
CUDA_VISIBLE_DEVICES="" python training/train_policy.py \
  --model c15 --manifest prepared/c15.json --output outputs/train-c15 \
  --check-assets
```

## Policy Training

The reference launch configuration uses 16 H200 GPUs, batch 11 per GPU and
gradient accumulation 1, giving a global batch of 176 eight-transition windows.
Run the following on each of two eight-GPU nodes, using `NODE_RANK=0` and
`NODE_RANK=1` respectively:

```bash
export MODEL=c15
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0
export MASTER_ADDR=<rank-zero-address> MASTER_PORT=29501
bash "scripts/train/$MODEL.sh" \
  --manifest "prepared/$MODEL.json" --output "outputs/train-$MODEL" --execute
```

Use shared asset/manifest/output paths on both nodes and a new output
directory. All five models have launch scripts. Each process selects the
appropriate source family; no global installation of `demottt` is needed.

For a short single-GPU development run:

```bash
CUDA_VISIBLE_DEVICES=0 NNODES=1 NPROC_PER_NODE=1 \
  bash scripts/train/c15.sh --manifest prepared/c15.json \
  --output outputs/c15-dev --batch-size 1 --memory-gib 55 \
  --stop-after-steps 2 --save-every 1 --execute
```

`--memory-gib` is a PyTorch allocator ceiling, not a minimum VRAM claim.
Inference memory recommendations do not apply to training. Adjust the
per-GPU batch with `--batch-size`; reducing it changes the global batch.

`--stop-after-steps` preserves the original learning-rate horizon for
C15/C30/C45/C15-wo. Full50 short checks instead use `--max-steps`; that option
changes the schedule horizon. Keep the listed horizon for the reference recipe.

### Save And Resume

C15/C30/C45/C15-wo save model, optimizer, scheduler, RNG, data cursor and TBPTT
state. Resume with the same world size and training configuration, into a
new output directory:

```bash
CUDA_VISIBLE_DEVICES=0 NNODES=1 NPROC_PER_NODE=1 \
  bash scripts/train/c15.sh --manifest prepared/c15.json \
  --output outputs/c15-resumed --batch-size 1 --memory-gib 55 \
  --stop-after-steps 3 --save-every 1 \
  --resume outputs/c15-dev/checkpoints/steps_2 --execute
```

Full50 saves model weights only; full optimizer-state resume is not supported
by that trainer. Its selected 240,000-step checkpoint is retained.

Weights are compatible with the public evaluator. Corpus/robot weights use
`checkpoints/steps_<step>/pytorch_model.pt`; Full50 uses
`checkpoints/steps_<step>_pytorch_model.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python training/check_policy_checkpoint.py \
  --model c15 --checkpoint outputs/c15-dev/checkpoints/steps_2/pytorch_model.pt \
  --step 2 --manifest prepared/c15.json --data-root "$ROBODEMO_DATA_ROOT" \
  --output outputs/c15-dev-inference
```

This loads the new checkpoint and checks two recorded transitions. For a
benchmark rollout, use the [evaluation guide](../docs/quickstart.md) with
the newly trained checkpoint.

## Refreward Training

The released scorer and 10,000-row training lookup are included in
`resources/refreward/` and `configs/robot_training_reference_map.json`.
Retraining is optional. To reconstruct features and train:

```bash
python training/download_assets.py --root "$ROBODEMO_ASSETS" \
  --only retrieval-qwen retrieval-dino
source training/env.example.sh
CUDA_VISIBLE_DEVICES="" python training/refreward/data.py
CUDA_VISIBLE_DEVICES="" python evaluation/build_retrieval_cache.py \
  --episodes resources/refreward/data/episodes.jsonl \
  --data-root "$ROBODEMO_DATA_ROOT" --device cpu --output retrieval-features
CUDA_VISIBLE_DEVICES="" python training/refreward/train.py \
  --features retrieval-features --output outputs/refreward --device cpu --execute
```

DINOv3 requires upstream Hugging Face access approval. Feature reconstruction
can be resumed with `--resume` on `build_retrieval_cache.py`.

The recipe uses all 15,093 retained conditions across 350 queries. The seven
unavailable conditions remain masked. Seed 0 and AdamW are used for 4,000
warmup/cosine updates at peak LR 1e-4, followed by 2,000 updates at LR 1e-5
with optimizer moments retained. Both stages retain their training states.

For a bounded save/resume check, extract query 368 and its candidates:

```bash
CUDA_VISIBLE_DEVICES="" python evaluation/build_retrieval_cache.py \
  --episodes resources/refreward/data/episodes.jsonl \
  --data-root "$ROBODEMO_DATA_ROOT" --device cpu --output smoke-features \
  --episode-ids 368 398 352 389 382 238 290 325 340 386 203 322 259
CUDA_VISIBLE_DEVICES="" python training/refreward/smoke.py \
  --features smoke-features --query 368 --output outputs/refreward-smoke
CUDA_VISIBLE_DEVICES="" python training/refreward/check_checkpoint.py \
  --features smoke-features --training-output outputs/refreward-smoke \
  --output outputs/refreward-smoke-inference.json
```

Use `--checkpoint` in [the retrieval example](../examples/README.md) to load a
replacement scorer. Query inputs remain the initial image and instruction.

## Tests And Validation

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
python -m pytest training/tests -q
for family in full50 corpus robot; do
  python -m pytest "training/policy/$family/tests" -q
done
```

To check training against the public evaluator specifically:

```bash
python -m pytest training/tests/test_evaluation_contract.py -q
```

This checks all five resolved configurations, shared numerical sources,
packed training inputs, strict initialization, CPU optimizer updates and
cross-process public-policy/scorer reloads using synthetic local tensors.
It requires neither model downloads nor a GPU.

[Validation notes](../docs/training-validation.md) distinguish current CPU
release checks from the previously recorded real-data training and inference
checks. Full-duration retraining was not repeated for this source release.

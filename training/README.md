# Training Pipeline

## 1. Labeling (Label Studio)

1. Jalankan Label Studio:
    ```bash
    docker compose --profile labeling up -d label-studio
    ```
2. Buka http://localhost:8080, login, buat project baru dengan **Import → JSON** file `label_schema.json`.
3. Upload 5000 foto ke folder `training/images/` dan import sebagai task source.
4. Annotate 7 field: jenis, jalur, area, lokasi, keterangan, pengukuran, tanggal_jam.
   - Bounding box per field (`RectangleLabels`)
   - TextArea isi value per region
5. Labeling guide:
    - `jenis`: tipe inspeksi/equipment (mis. "Inspeksi Harian Conveyor")
    - `jalur`: format `JL-XX`, hindari variasi
    - `tanggal_jam`: ISO 8601 `YYYY-MM-DDTHH:MM:SS+07:00`
    - `pengukuran`: JSON object, contoh `{"temp_c": "47"}`
6. Setelah >=500 foto, Export → JSON → `training/label-studio-export.json`.

## 2. Konversi ke SFT

```bash
python training/dataset_format.py \
    --input training/label-studio-export.json \
    --out data/train.jsonl \
    --image-root training/images
```

## 3. Fine-tune LoRA

Kebutuhan hardware:
- 1x GPU 24GB → `--batch 1 --grad-accum 16 --rank 32`
- 2x GPU 24GB → `--batch 2 --grad-accum 8 --rank 64`

```bash
python training/finetune_lora.py \
    --data data/train.jsonl \
    --base Qwen/Qwen2.5-VL-7B-Instruct \
    --output checkpoints/qwen25vl-ocr-lora-v1 \
    --epochs 3 --lr 2e-4 --rank 32 --batch 1 --grad-accum 16
```

Merge LoRA ke base model untuk deployment:

```bash
python training/merge_lora.py \
    --base Qwen/Qwen2.5-VL-7B-Instruct \
    --lora checkpoints/qwen25vl-ocr-lora-v1 \
    --out checkpoints/qwen25vl-ocr-merged-v1
```

Update `.env`:
```
DEMO_MODE=false
VLM_MODEL_PATH=./checkpoints/qwen25vl-ocr-merged-v1
```

## 4. Evaluasi

```bash
python training/eval.py \
    --data data/test.jsonl \
    --model qwen25vl-ocr-merged-v1 \
    --vllm-url http://localhost:8001/v1 \
    --out reports/eval_v1.json
```

Target metrics:
- Overall field-accuracy >= 97%
- per-field minimum >= 95% (jenis/jalur/area >= 98%)
- CER keterangan <= 0.05
- tanggal_jam_accuracy_60s >= 95%
- pengukuran_accuracy >= 95%
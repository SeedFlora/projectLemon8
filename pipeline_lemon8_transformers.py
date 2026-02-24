import gc
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"


@dataclass
class Config:
    input_xlsx: Path = Path(r"D:\lemon 8 bu kania\Lemon8 Olah Data New (2).xlsx")
    output_dir: Path = Path(r"D:\lemon 8 bu kania\outputs")
    cleaned_xlsx: Path = Path(r"D:\lemon 8 bu kania\outputs\Lemon8_Olah_Data_Cleaned_LLM.xlsx")
    balanced_csv: Path = Path(r"D:\lemon 8 bu kania\outputs\balanced_training_data.csv")
    metrics_json: Path = Path(r"D:\lemon 8 bu kania\outputs\model_metrics.json")
    best_model_info_json: Path = Path(r"D:\lemon 8 bu kania\outputs\best_model_info.json")
    llm_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    model_candidates: Tuple[str, ...] = (
        "indobenchmark/indobert-base-p1",
        "indobenchmark/indobert-base-p2",
        "indolem/indobert-base-uncased",
        "cahya/bert-base-indonesian-522M",
        "cahya/roberta-base-indonesian-522M",
    )
    random_state: int = 42
    test_size: float = 0.2
    epochs: int = 3
    max_length: int = 256
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01


TARGET_LABELS = ["AI Scanning", "Skin Detection", "Face Recognition"]
LABEL_MAP = {name.lower(): name for name in TARGET_LABELS}
LABEL_TYPOS = {
    "ai scanning": "AI Scanning",
    "ai scanning ": "AI Scanning",
    "ai scaning": "AI Scanning",
    "skin detection": "Skin Detection",
    "skin detecion": "Skin Detection",
    "face recognition": "Face Recognition",
    "face recognitiin": "Face Recognition",
    "face recognition ": "Face Recognition",
}
WORD_BY_LABEL = {
    "AI Scanning": "analisa ai",
    "Skin Detection": "kulit",
    "Face Recognition": "wajah",
}


def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonicalize_label(label: str) -> str:
    if pd.isna(label):
        return np.nan
    raw = clean_text(label)
    if not raw:
        return np.nan
    lower = raw.lower()
    if lower in LABEL_TYPOS:
        return LABEL_TYPOS[lower]
    if lower in LABEL_MAP:
        return LABEL_MAP[lower]
    return raw


def load_relevant_data(cfg: Config) -> pd.DataFrame:
    sheet_3 = pd.read_excel(cfg.input_xlsx, sheet_name="3 Fitur")
    sheet_3 = sheet_3[["content", "score", "at", "word", "aspect"]].copy()
    sheet_3["content"] = sheet_3["content"].map(clean_text)
    sheet_3["word"] = sheet_3["word"].map(clean_text)
    sheet_3["aspect"] = sheet_3["aspect"].map(canonicalize_label)
    sheet_3 = sheet_3[sheet_3["content"] != ""].reset_index(drop=True)
    return sheet_3


def parse_llm_output(text: str) -> Tuple[str, str]:
    text_clean = clean_text(text)
    text_lower = text_clean.lower()

    label = None
    for key, canonical in LABEL_TYPOS.items():
        if key in text_lower:
            label = canonical
            break
    if label is None:
        for lbl in TARGET_LABELS:
            if lbl.lower() in text_lower:
                label = lbl
                break
    if label is None:
        label = "AI Scanning"

    word = WORD_BY_LABEL[label]
    json_match = re.search(r"\{.*\}", text_clean)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            candidate_word = clean_text(payload.get("word", ""))
            if candidate_word:
                word = candidate_word.lower()
            candidate_label = clean_text(payload.get("label", ""))
            if candidate_label:
                label = canonicalize_label(candidate_label)
                if label not in TARGET_LABELS:
                    label = parse_llm_output(candidate_label)[0]
        except Exception:
            pass
    return label, word


def llm_label_missing_rows(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    missing_mask = df["aspect"].isna()
    if missing_mask.sum() == 0:
        return df

    tokenizer = AutoTokenizer.from_pretrained(cfg.llm_model_id)
    llm = AutoModelForCausalLM.from_pretrained(
        cfg.llm_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    generator = pipeline(
        "text-generation",
        model=llm,
        tokenizer=tokenizer,
    )

    def build_prompt(user_text: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "Anda analis NLP untuk ulasan aplikasi. "
                    "Klasifikasikan ulasan ke satu label: AI Scanning, Skin Detection, atau Face Recognition. "
                    "Balas JSON valid saja dengan format: "
                    '{"label":"<AI Scanning|Skin Detection|Face Recognition>","word":"<kata/frasa pendek>"}'
                ),
            },
            {
                "role": "user",
                "content": (
                    "Definisi label:\n"
                    "- AI Scanning: analisa AI / scan AI / rekomendasi otomatis.\n"
                    "- Skin Detection: deteksi jenis atau kondisi kulit, jerawat, skintone, skincare cocok.\n"
                    "- Face Recognition: bentuk wajah, tipe muka, contoh muka kurus/chubby.\n\n"
                    f'Ulasan: "{user_text}"'
                ),
            },
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    idxs = df.index[missing_mask].tolist()
    prompts = [build_prompt(df.loc[i, "content"]) for i in idxs]
    inferred_labels: List[str] = []
    inferred_words: List[str] = []

    batch_size = 8
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        outputs = generator(
            batch_prompts,
            max_new_tokens=60,
            do_sample=False,
            temperature=None,
            return_full_text=False,
            batch_size=batch_size,
        )
        for out in outputs:
            completion = out[0]["generated_text"] if isinstance(out, list) else out["generated_text"]
            label, word = parse_llm_output(completion)
            inferred_labels.append(label)
            inferred_words.append(word)

    df.loc[idxs, "aspect"] = inferred_labels
    missing_word_mask = df.loc[idxs, "word"].astype(str).str.strip().isin(["", "nan", "None"])
    for local_pos, row_idx in enumerate(idxs):
        if missing_word_mask.iloc[local_pos]:
            df.loc[row_idx, "word"] = inferred_words[local_pos]
    df["aspect"] = df["aspect"].map(canonicalize_label)
    df = df[df["aspect"].isin(TARGET_LABELS)].reset_index(drop=True)

    del generator
    del llm
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df


def upsample_balance(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    counts = df["aspect"].value_counts()
    max_count = counts.max()
    parts = []
    for label, group in df.groupby("aspect"):
        parts.append(
            resample(
                group,
                replace=True,
                n_samples=max_count,
                random_state=cfg.random_state,
            )
        )
    balanced = pd.concat(parts, ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=cfg.random_state).reset_index(drop=True)
    return balanced


def to_hf_dataset(
    df: pd.DataFrame,
    label2id: Dict[str, int],
    test_size: float,
    random_state: int,
) -> Tuple[Dataset, Dataset]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["aspect"],
    )
    train_df = train_df[["content", "aspect"]].copy()
    test_df = test_df[["content", "aspect"]].copy()
    train_df["label"] = train_df["aspect"].map(label2id)
    test_df["label"] = test_df["aspect"].map(label2id)
    return Dataset.from_pandas(train_df, preserve_index=False), Dataset.from_pandas(
        test_df, preserve_index=False
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def train_model_candidates(df_balanced: pd.DataFrame, cfg: Config) -> Tuple[Path, Dict]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = cfg.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    label2id = {label: i for i, label in enumerate(TARGET_LABELS)}
    id2label = {i: label for label, i in label2id.items()}
    train_ds, test_ds = to_hf_dataset(df_balanced, label2id, cfg.test_size, cfg.random_state)

    metrics_all: Dict[str, Dict] = {}
    best_model_dir: Path = None
    best_f1 = -1.0

    for model_id in cfg.model_candidates:
        model_tag = model_id.replace("/", "__")
        run_dir = models_dir / model_tag
        run_dir.mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=len(TARGET_LABELS),
            label2id=label2id,
            id2label=id2label,
        )

        def tokenize_batch(batch):
            return tokenizer(
                batch["content"],
                truncation=True,
                max_length=cfg.max_length,
            )

        train_tok = train_ds.map(tokenize_batch, batched=True)
        test_tok = test_ds.map(tokenize_batch, batched=True)

        collator = DataCollatorWithPadding(tokenizer=tokenizer)
        args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"),
            num_train_epochs=cfg.epochs,
            learning_rate=cfg.learning_rate,
            per_device_train_batch_size=cfg.train_batch_size,
            per_device_eval_batch_size=cfg.eval_batch_size,
            weight_decay=cfg.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            logging_steps=10,
            fp16=torch.cuda.is_available(),
            report_to=[],
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=test_tok,
            processing_class=tokenizer,
            data_collator=collator,
            compute_metrics=compute_metrics,
        )

        trainer.train()
        eval_metrics = trainer.evaluate()
        trainer.save_model(str(run_dir))
        tokenizer.save_pretrained(str(run_dir))

        model_metrics = {
            "eval_accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
            "eval_f1_macro": float(eval_metrics.get("eval_f1_macro", 0.0)),
            "eval_f1_weighted": float(eval_metrics.get("eval_f1_weighted", 0.0)),
        }
        metrics_all[model_id] = model_metrics

        if model_metrics["eval_f1_macro"] > best_f1:
            best_f1 = model_metrics["eval_f1_macro"]
            best_model_dir = run_dir

        del trainer
        del model
        del tokenizer
        del train_tok
        del test_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(cfg.metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_all, f, ensure_ascii=False, indent=2)

    return best_model_dir, metrics_all


def fill_full_workbook_with_best_model(
    best_model_dir: Path,
    cfg: Config,
) -> None:
    classifier = pipeline(
        "text-classification",
        model=str(best_model_dir),
        tokenizer=str(best_model_dir),
        device=0 if torch.cuda.is_available() else -1,
        truncation=True,
        max_length=cfg.max_length,
    )

    xls = pd.ExcelFile(cfg.input_xlsx)
    writer = pd.ExcelWriter(cfg.cleaned_xlsx, engine="openpyxl")

    for sheet_name in xls.sheet_names:
        df = pd.read_excel(cfg.input_xlsx, sheet_name=sheet_name)
        if "content" not in df.columns:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            continue

        df["content"] = df["content"].map(clean_text)
        if "aspect" not in df.columns:
            df["aspect"] = np.nan
        if "word" not in df.columns:
            df["word"] = np.nan

        df["aspect"] = df["aspect"].map(canonicalize_label)
        missing_mask = df["aspect"].isna() & df["content"].ne("")
        texts = df.loc[missing_mask, "content"].tolist()

        if texts:
            preds = classifier(texts, batch_size=64)
            pred_labels = [p["label"] for p in preds]
            df.loc[missing_mask, "aspect"] = pred_labels

        missing_word_mask = df["word"].isna() | df["word"].astype(str).str.strip().eq("")
        df.loc[missing_word_mask, "word"] = df.loc[missing_word_mask, "aspect"].map(
            lambda x: WORD_BY_LABEL.get(x, np.nan)
        )

        df.to_excel(writer, sheet_name=sheet_name, index=False)

    writer.close()

    del classifier
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_hf_gradio_assets(best_model_dir: Path, cfg: Config) -> None:
    hf_space_dir = cfg.output_dir / "hf_space"
    hf_space_dir.mkdir(parents=True, exist_ok=True)

    app_py = hf_space_dir / "app.py"
    if not app_py.exists():
        app_py.write_text(
            (
                "import os\n"
                "from pathlib import Path\n"
                "import gradio as gr\n"
                "from transformers import pipeline\n\n"
                "BASE_DIR = Path(__file__).resolve().parent\n"
                "MODEL_ID = os.getenv('MODEL_ID', str((BASE_DIR.parent / 'models' / 'best').resolve()))\n\n"
                "clf = pipeline('text-classification', model=MODEL_ID, tokenizer=MODEL_ID)\n\n"
                "def predict_label(text):\n"
                "    text = (text or '').strip()\n"
                "    if not text:\n"
                "        return {'error': 'Teks kosong'}\n"
                "    pred = clf(text, truncation=True, max_length=256)[0]\n"
                "    return {'label': pred['label'], 'score': float(pred['score'])}\n\n"
                "demo = gr.Interface(\n"
                "    fn=predict_label,\n"
                "    inputs=gr.Textbox(lines=4, label='Masukkan ulasan'),\n"
                "    outputs=gr.JSON(label='Prediksi'),\n"
                "    title='Lemon8 3-Fitur Classifier',\n"
                "    description='Klasifikasi ke AI Scanning, Skin Detection, atau Face Recognition.'\n"
                ")\n\n"
                "if __name__ == '__main__':\n"
                "    demo.launch()\n"
            ),
            encoding="utf-8",
        )

    req_txt = hf_space_dir / "requirements.txt"
    required_deps = [
        "gradio>=5.0.0",
        "transformers>=4.45.0",
        "torch>=2.0.0",
        "sentencepiece>=0.2.0",
        "pandas>=2.0.0",
        "numpy>=1.26.0",
        "matplotlib>=3.8.0",
        "scikit-learn>=1.5.0",
        "wordcloud>=1.9.3",
        "openpyxl>=3.1.0",
        "plotly>=5.24.0",
    ]
    if req_txt.exists():
        existing = [line.strip() for line in req_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        dep_set = set(existing)
        for dep in required_deps:
            if dep not in dep_set:
                existing.append(dep)
        req_txt.write_text("\n".join(existing) + "\n", encoding="utf-8")
    else:
        req_txt.write_text("\n".join(required_deps) + "\n", encoding="utf-8")

    deploy_py = cfg.output_dir / "deploy_to_hf.py"
    deploy_py.write_text(
        (
            "import os\n"
            "from pathlib import Path\n"
            "from huggingface_hub import HfApi\n\n"
            "BASE_DIR = Path(__file__).resolve().parent\n"
            "api = HfApi()\n"
            "token = os.getenv('HF_TOKEN')\n"
            "model_repo = os.getenv('HF_MODEL_REPO')\n"
            "space_repo = os.getenv('HF_SPACE_REPO')\n\n"
            "if not token:\n"
            "    raise SystemExit('HF_TOKEN belum di-set')\n"
            "if not model_repo or not space_repo:\n"
            "    raise SystemExit('Set HF_MODEL_REPO dan HF_SPACE_REPO terlebih dulu')\n\n"
            "api.create_repo(repo_id=model_repo, repo_type='model', token=token, exist_ok=True)\n"
            "api.upload_folder(\n"
            "    repo_id=model_repo,\n"
            "    repo_type='model',\n"
            "    folder_path=str(BASE_DIR / 'models' / 'best'),\n"
            "    token=token,\n"
            ")\n\n"
            "api.create_repo(\n"
            "    repo_id=space_repo,\n"
            "    repo_type='space',\n"
            "    token=token,\n"
            "    exist_ok=True,\n"
            "    space_sdk='gradio',\n"
            ")\n"
            "api.upload_folder(\n"
            "    repo_id=space_repo,\n"
            "    repo_type='space',\n"
            "    folder_path=str(BASE_DIR / 'hf_space'),\n"
            "    token=token,\n"
            ")\n\n"
            "print('Upload model dan space selesai.')\n"
        ),
        encoding="utf-8",
    )

    best_dir = cfg.output_dir / "models" / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    for item in best_model_dir.iterdir():
        target = best_dir / item.name
        if item.is_file():
            target.write_bytes(item.read_bytes())


def main():
    cfg = Config()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_relevant_data(cfg)
    df = llm_label_missing_rows(df, cfg)
    balanced = upsample_balance(df, cfg)
    balanced.to_csv(cfg.balanced_csv, index=False, encoding="utf-8")

    best_model_dir, metrics_all = train_model_candidates(balanced, cfg)

    best_entry = max(metrics_all.items(), key=lambda x: x[1]["eval_f1_macro"])
    best_info = {
        "best_model_id": best_entry[0],
        "best_metrics": best_entry[1],
        "best_model_dir": str(best_model_dir),
        "cleaned_xlsx": str(cfg.cleaned_xlsx),
        "balanced_csv": str(cfg.balanced_csv),
    }
    with open(cfg.best_model_info_json, "w", encoding="utf-8") as f:
        json.dump(best_info, f, ensure_ascii=False, indent=2)

    fill_full_workbook_with_best_model(best_model_dir, cfg)
    write_hf_gradio_assets(best_model_dir, cfg)

    print("Pipeline selesai.")
    print(json.dumps(best_info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

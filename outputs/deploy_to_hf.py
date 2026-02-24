import os
from pathlib import Path
from huggingface_hub import HfApi

BASE_DIR = Path(__file__).resolve().parent
api = HfApi()
token = os.getenv('HF_TOKEN')
model_repo = os.getenv('HF_MODEL_REPO')
space_repo = os.getenv('HF_SPACE_REPO')

if not token:
    raise SystemExit('HF_TOKEN belum di-set')
if not model_repo or not space_repo:
    raise SystemExit('Set HF_MODEL_REPO dan HF_SPACE_REPO terlebih dulu')

api.create_repo(repo_id=model_repo, repo_type='model', token=token, exist_ok=True)
api.upload_folder(
    repo_id=model_repo,
    repo_type='model',
    folder_path=str(BASE_DIR / 'models' / 'best'),
    token=token,
)

api.create_repo(
    repo_id=space_repo,
    repo_type='space',
    token=token,
    exist_ok=True,
    space_sdk='gradio',
)
api.upload_folder(
    repo_id=space_repo,
    repo_type='space',
    folder_path=str(BASE_DIR / 'hf_space'),
    token=token,
)

print('Upload model dan space selesai.')

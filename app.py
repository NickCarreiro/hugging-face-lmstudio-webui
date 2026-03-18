import json
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import requests
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

PORT = int(os.environ.get("PORT", "8010"))
HF_TOKEN = os.environ.get("HF_TOKEN") or None
DEFAULT_MODEL_ID = os.environ.get("HF_MODEL_ID", "distilgpt2")
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))

CACHE_ROOT = Path("/data/hf_cache")
MODELS_DIR = CACHE_ROOT / "models"
CONFIG_PATH = CACHE_ROOT / "runtime_config.json"
META_FILENAME = ".hf_local_meta.json"
MODEL_CATALOG_PATH = Path(os.environ.get("HF_MODEL_CATALOG_PATH", "/app/model_catalog.txt"))
LMSTUDIO_URL = os.environ.get("LMSTUDIO_URL", "http://host.docker.internal:40001").rstrip("/")
LMSTUDIO_BROWSER_URL = os.environ.get("LMSTUDIO_BROWSER_URL", "http://localhost:40001").rstrip("/")

DEFAULT_MODEL_CATALOG = [
    "distilgpt2",
    "gpt2",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/phi-2",
    "microsoft/Phi-3-mini-4k-instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
    "google/gemma-2-9b-it",
    "MistralAI/Mistral-7B-Instruct-v0.3",
    "HuggingFaceH4/zephyr-7b-beta",
    "tiiuae/falcon-rw-1b",
    "tiiuae/falcon-7b-instruct",
    "facebook/opt-1.3b",
    "facebook/opt-2.7b",
    "bigscience/bloom-560m",
    "bigscience/bloomz-560m",
    "EleutherAI/gpt-neo-1.3B",
    "EleutherAI/pythia-1.4b-deduped",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "DavidAU/GLM-4.7-Flash-Uncensored-Heretic-NEO-CODE-Imatrix-MAX-GGUF",
    "ibm-granite/granite-3.1-2b-instruct",
    "NousResearch/Hermes-2-Pro-Llama-3-8B",
    "hf-internal-testing/tiny-random-gpt2",
]

MODELS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_model_catalog() -> list[str]:
    if MODEL_CATALOG_PATH.exists():
        ids: list[str] = []
        for line in MODEL_CATALOG_PATH.read_text(encoding="utf-8").splitlines():
            model_id = line.strip()
            if not model_id or model_id.startswith("#"):
                continue
            ids.append(model_id)
        if ids:
            return sorted(dict.fromkeys(ids), key=str.casefold)
    return list(DEFAULT_MODEL_CATALOG)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", text)[:120].strip("._-") or "model"


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def format_bytes(num: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num} B"


class PullRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=200)
    revision: str | None = Field(default=None, max_length=200)


class ApplyRequest(BaseModel):
    source_kind: str = Field(pattern=r"^(hub|local)$")
    value: str = Field(min_length=1, max_length=300)


class SettingsRequest(BaseModel):
    max_new_tokens: int = Field(ge=16, le=2048)
    temperature: float = Field(ge=0.0, le=2.0)
    top_p: float = Field(ge=0.05, le=1.0)
    repetition_penalty: float = Field(ge=0.8, le=2.0)


class LMStudioDownloadRequest(BaseModel):
    model: str = Field(min_length=1, max_length=500)


def normalize_lmstudio_model_ref(model: str) -> str:
    value = model.strip()
    if not value:
        return value
    if value.startswith("http://") or value.startswith("https://"):
        return value
    return f"https://huggingface.co/{value}"


def call_lmstudio(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    url = f"{LMSTUDIO_URL}{path}"
    try:
        response = requests.request(method=method, url=url, json=payload, timeout=20)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"LM Studio unreachable at {LMSTUDIO_URL}: {exc}") from exc

    try:
        data = response.json()
    except ValueError:
        data = {"raw": response.text}

    if response.status_code >= 400:
        detail = data.get("error") or data.get("message") or data
        raise HTTPException(status_code=502, detail=f"LM Studio error: {detail}")

    return response.status_code, data


class ModelManager:
    def __init__(self) -> None:
        self.lock = threading.RLock()

        self.model = None
        self.tokenizer = None
        self.device = "cpu"

        self.status = "starting"
        self.error = None
        self.loading_model = False
        self.last_loaded_at = None

        self.active_model_ref = DEFAULT_MODEL_ID
        self.active_model_label = DEFAULT_MODEL_ID
        self.target_model_label = DEFAULT_MODEL_ID

        self.max_new_tokens = DEFAULT_MAX_NEW_TOKENS
        self.temperature = 0.7
        self.top_p = 0.9
        self.repetition_penalty = 1.1

        self.pulling = False
        self.pull_target = None
        self.pull_message = None
        self.pull_error = None
        self.last_pull_at = None

        self._load_config()

    def _load_config(self) -> None:
        if not CONFIG_PATH.exists():
            return

        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return

        model_ref = str(data.get("active_model_ref") or DEFAULT_MODEL_ID)
        model_label = str(data.get("active_model_label") or model_ref)

        # If a local model was configured but removed, fall back safely.
        if model_label.startswith("local:") and not Path(model_ref).exists():
            model_ref = DEFAULT_MODEL_ID
            model_label = DEFAULT_MODEL_ID

        self.active_model_ref = model_ref
        self.active_model_label = model_label
        self.target_model_label = model_label

        self.max_new_tokens = int(data.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)
        self.temperature = float(data.get("temperature") or 0.7)
        self.top_p = float(data.get("top_p") or 0.9)
        self.repetition_penalty = float(data.get("repetition_penalty") or 1.1)

    def _save_config(self) -> None:
        data = {
            "active_model_ref": self.active_model_ref,
            "active_model_label": self.active_model_label,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "updated_at": utc_now(),
        }
        CONFIG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load_model(self, model_ref: str):
        use_token = HF_TOKEN and not Path(model_ref).exists()
        kwargs = {"token": HF_TOKEN} if use_token else {}

        tokenizer = AutoTokenizer.from_pretrained(model_ref, **kwargs)
        model = AutoModelForCausalLM.from_pretrained(model_ref, **kwargs)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        return tokenizer, model, device

    def _apply_worker(self, model_ref: str, model_label: str) -> None:
        try:
            tokenizer, model, device = self._load_model(model_ref)
            with self.lock:
                self.tokenizer = tokenizer
                self.model = model
                self.device = device
                self.active_model_ref = model_ref
                self.active_model_label = model_label
                self.target_model_label = model_label
                self.status = "ready"
                self.error = None
                self.loading_model = False
                self.last_loaded_at = utc_now()
                self._save_config()
        except Exception as exc:
            with self.lock:
                self.status = "error"
                self.error = str(exc)
                self.loading_model = False

    def start_apply(self, source_kind: str, value: str) -> tuple[bool, str]:
        if source_kind == "local":
            folder = safe_name(value)
            model_dir = MODELS_DIR / folder
            if not model_dir.exists():
                return False, f"Local model '{folder}' not found"
            model_ref = str(model_dir)
            model_label = f"local:{folder}"
        elif source_kind == "hub":
            model_ref = value.strip()
            model_label = model_ref
            if not model_ref:
                return False, "Model id cannot be empty"
        else:
            return False, "Invalid source_kind"

        with self.lock:
            if self.loading_model:
                return False, "A model load is already in progress"
            self.loading_model = True
            self.status = "loading"
            self.error = None
            self.target_model_label = model_label

        threading.Thread(
            target=self._apply_worker,
            args=(model_ref, model_label),
            daemon=True,
        ).start()
        return True, "Model load started"

    def _write_meta(self, folder: str, model_id: str, revision: str | None) -> None:
        model_dir = MODELS_DIR / folder
        data = {
            "folder": folder,
            "model_id": model_id,
            "revision": revision,
            "downloaded_at": utc_now(),
            "size_bytes": dir_size_bytes(model_dir),
        }
        (model_dir / META_FILENAME).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _pull_worker(self, model_id: str, revision: str | None, folder: str) -> None:
        try:
            target_dir = MODELS_DIR / folder
            target_dir.mkdir(parents=True, exist_ok=True)

            kwargs = {
                "repo_id": model_id,
                "local_dir": str(target_dir),
                "local_dir_use_symlinks": False,
                "resume_download": True,
            }
            if revision:
                kwargs["revision"] = revision
            if HF_TOKEN:
                kwargs["token"] = HF_TOKEN

            snapshot_download(**kwargs)
            self._write_meta(folder, model_id, revision)

            with self.lock:
                self.pulling = False
                self.pull_target = None
                self.pull_message = f"Downloaded to local:{folder}"
                self.pull_error = None
                self.last_pull_at = utc_now()
        except Exception as exc:
            with self.lock:
                self.pulling = False
                self.pull_target = None
                self.pull_message = None
                self.pull_error = str(exc)

    def start_pull(self, model_id: str, revision: str | None) -> tuple[bool, str]:
        model_id = model_id.strip()
        if not model_id:
            return False, "model_id cannot be empty"

        rev_suffix = f"__{safe_name(revision)}" if revision else ""
        folder = safe_name(model_id.replace("/", "__")) + rev_suffix

        with self.lock:
            if self.pulling:
                return False, "A pull is already in progress"
            self.pulling = True
            self.pull_target = f"{model_id}@{revision}" if revision else model_id
            self.pull_message = None
            self.pull_error = None

        threading.Thread(
            target=self._pull_worker,
            args=(model_id, revision, folder),
            daemon=True,
        ).start()
        return True, f"Pull started -> local:{folder}"

    def update_settings(
        self,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ) -> None:
        with self.lock:
            self.max_new_tokens = max_new_tokens
            self.temperature = temperature
            self.top_p = top_p
            self.repetition_penalty = repetition_penalty
            self._save_config()

    def remove_local_model(self, folder: str) -> tuple[bool, str]:
        folder = safe_name(folder)
        path = MODELS_DIR / folder

        if not path.exists():
            return False, f"Local model '{folder}' not found"

        with self.lock:
            if self.active_model_label == f"local:{folder}":
                return False, "Cannot remove the currently active local model"
            if self.pulling and self.pull_target and folder in self.pull_target:
                return False, "Cannot remove while this model pull is in progress"

        shutil.rmtree(path)
        return True, f"Removed local:{folder}"

    def local_models(self) -> list[dict]:
        models: list[dict] = []
        for d in sorted(MODELS_DIR.iterdir() if MODELS_DIR.exists() else [], key=lambda p: p.name):
            if not d.is_dir():
                continue

            meta_path = d / META_FILENAME
            meta = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            size_bytes = int(meta.get("size_bytes") or 0)
            models.append(
                {
                    "folder": d.name,
                    "label": f"local:{d.name}",
                    "model_id": meta.get("model_id"),
                    "revision": meta.get("revision"),
                    "downloaded_at": meta.get("downloaded_at"),
                    "size_bytes": size_bytes,
                    "size_human": format_bytes(size_bytes) if size_bytes > 0 else "-",
                    "active": self.active_model_label == f"local:{d.name}",
                }
            )
        return models

    def status_payload(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "error": self.error,
                "loading_model": self.loading_model,
                "active_model": self.active_model_label,
                "target_model": self.target_model_label,
                "device": self.device,
                "last_loaded_at": self.last_loaded_at,
                "settings": {
                    "max_new_tokens": self.max_new_tokens,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "repetition_penalty": self.repetition_penalty,
                },
                "pull": {
                    "in_progress": self.pulling,
                    "target": self.pull_target,
                    "message": self.pull_message,
                    "error": self.pull_error,
                    "last_pull_at": self.last_pull_at,
                },
                "chat_path": "/chat",
            }

    def snapshot_for_inference(self):
        with self.lock:
            if self.status != "ready" or self.model is None or self.tokenizer is None:
                return None
            return {
                "tokenizer": self.tokenizer,
                "model": self.model,
                "device": self.device,
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "repetition_penalty": self.repetition_penalty,
            }

    def bootstrap(self) -> None:
        if self.active_model_label.startswith("local:") and not Path(self.active_model_ref).exists():
            self.active_model_ref = DEFAULT_MODEL_ID
            self.active_model_label = DEFAULT_MODEL_ID
            self.target_model_label = DEFAULT_MODEL_ID
        ok, msg = self.start_apply("hub", self.active_model_label) if not self.active_model_label.startswith("local:") else self.start_apply("local", self.active_model_label.split(":", 1)[1])
        if not ok:
            self.status = "error"
            self.error = msg


manager = ModelManager()
manager.bootstrap()


def _build_prompt(message: str, history: list[tuple[str, str]]) -> str:
    history = history or []
    chunks = ["You are a concise, helpful assistant. Keep answers practical and direct."]
    for user_msg, assistant_msg in history[-8:]:
        chunks.append(f"User: {user_msg}")
        chunks.append(f"Assistant: {assistant_msg}")
    chunks.append(f"User: {message}")
    chunks.append("Assistant:")
    return "\n".join(chunks)


def chat(message: str, history: list[tuple[str, str]]) -> str:
    snapshot = manager.snapshot_for_inference()
    if snapshot is None:
        return "Model is not ready. Check the admin page at /."

    tokenizer = snapshot["tokenizer"]
    model = snapshot["model"]
    device = snapshot["device"]

    prompt = _build_prompt(message, history)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=snapshot["max_new_tokens"],
            do_sample=True,
            temperature=snapshot["temperature"],
            top_p=snapshot["top_p"],
            repetition_penalty=snapshot["repetition_penalty"],
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][input_ids.shape[-1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return reply or "I don't have a response for that yet."


ADMIN_HTML = """<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Hugging Face Local Admin</title>
  <style>
    :root {
      --bg: #eef2f7;
      --card: #ffffff;
      --ink: #182230;
      --muted: #4b5563;
      --accent: #0f766e;
      --danger: #b91c1c;
      --border: #d1d5db;
    }
    body {
      margin: 0;
      background: radial-gradient(circle at top right, #dff1ee, transparent 45%), var(--bg);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      color: var(--ink);
    }
    .wrap {
      max-width: 1200px;
      margin: 28px auto;
      padding: 0 16px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
      margin-bottom: 14px;
    }
    h1, h2 {
      margin: 0 0 8px;
    }
    p {
      margin: 6px 0;
      color: var(--muted);
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 14px;
      align-items: start;
    }
    .grid2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
    }
    .kv {
      display: grid;
      grid-template-columns: 150px 1fr;
      gap: 6px 10px;
      font-size: 0.95rem;
      margin-top: 8px;
    }
    .k { color: var(--muted); }
    .v { font-weight: 600; word-break: break-word; }
    label { display: grid; gap: 4px; font-size: 0.92rem; }
    input, select {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 10px;
      font-size: 0.95rem;
      background: #fff;
    }
    select {
      min-height: 260px;
    }
    button {
      border: 0;
      border-radius: 10px;
      padding: 9px 12px;
      cursor: pointer;
      background: var(--accent);
      color: #fff;
      font-weight: 600;
      font-size: 0.92rem;
    }
    button.secondary { background: #334155; }
    button.danger { background: var(--danger); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .msg { font-size: 0.9rem; min-height: 1.1rem; }
    .err { color: var(--danger); white-space: pre-wrap; }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 8px;
      font-size: 0.92rem;
    }
    th, td {
      border-bottom: 1px solid var(--border);
      text-align: left;
      padding: 8px 6px;
      vertical-align: top;
    }
    th { color: var(--muted); font-weight: 600; }
    .row-actions { display: flex; gap: 6px; flex-wrap: wrap; }
    .chip {
      display: inline-block;
      background: #d1fae5;
      color: #065f46;
      border-radius: 999px;
      padding: 2px 8px;
      font-size: 0.75rem;
      margin-left: 6px;
    }
    .tip {
      margin-top: 8px;
      font-size: 0.82rem;
      color: #475569;
    }
    a { color: #0b5ed7; text-decoration: none; font-weight: 600; }
    @media (max-width: 980px) {
      .layout {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div class=\"wrap\">
    <div class=\"card\">
      <h1>Hugging Face Local Admin</h1>
      <p>Manage downloaded models, apply active model, tune runtime settings, and use chat at <a href=\"/chat\" target=\"_blank\" rel=\"noopener\">/chat</a>.</p>
    </div>

    <div class=\"layout\">
      <div>
        <div class=\"card\">
          <h2>Runtime Status</h2>
          <div class=\"kv\">
            <div class=\"k\">Service</div><div class=\"v\" id=\"svc_status\">-</div>
            <div class=\"k\">Active Model</div><div class=\"v\" id=\"active_model\">-</div>
            <div class=\"k\">Target Model</div><div class=\"v\" id=\"target_model\">-</div>
            <div class=\"k\">Device</div><div class=\"v\" id=\"device\">-</div>
            <div class=\"k\">Last Loaded</div><div class=\"v\" id=\"loaded_at\">-</div>
            <div class=\"k\">Pull State</div><div class=\"v\" id=\"pull_state\">-</div>
          </div>
          <p class=\"err\" id=\"status_error\"></p>
        </div>

        <div class=\"grid2\">
          <div class=\"card\">
            <h2>Pull Model</h2>
            <p>Download from Hugging Face Hub into local storage on this machine.</p>
            <label>Model ID
              <input id=\"pull_model_id\" list=\"catalog_datalist\" placeholder=\"distilgpt2\" />
            </label>
            <label>Revision (optional)
              <input id=\"pull_revision\" placeholder=\"main\" />
            </label>
            <div style=\"margin-top:8px;\"><button id=\"pull_btn\">Pull Model</button></div>
            <p class=\"msg\" id=\"pull_msg\"></p>
          </div>

          <div class=\"card\">
            <h2>Apply Hub Model</h2>
            <p>Load a model directly from Hub (without local pull).</p>
            <label>Model ID
              <input id=\"apply_hub_id\" list=\"catalog_datalist\" placeholder=\"distilgpt2\" />
            </label>
            <div style=\"margin-top:8px;\"><button id=\"apply_hub_btn\" class=\"secondary\">Apply Hub Model</button></div>
            <p class=\"msg\" id=\"apply_hub_msg\"></p>
          </div>
        </div>

        <div class=\"card\">
          <h2>Generation Settings</h2>
          <p>These apply live to chat generation.</p>
          <div class=\"grid2\">
            <label>Max New Tokens
              <input id=\"set_max_new_tokens\" type=\"number\" min=\"16\" max=\"2048\" />
            </label>
            <label>Temperature
              <input id=\"set_temperature\" type=\"number\" step=\"0.05\" min=\"0\" max=\"2\" />
            </label>
            <label>Top P
              <input id=\"set_top_p\" type=\"number\" step=\"0.01\" min=\"0.05\" max=\"1\" />
            </label>
            <label>Repetition Penalty
              <input id=\"set_repetition_penalty\" type=\"number\" step=\"0.05\" min=\"0.8\" max=\"2\" />
            </label>
          </div>
          <div style=\"margin-top:10px;\"><button id=\"save_settings_btn\">Save Settings</button></div>
          <p class=\"msg\" id=\"settings_msg\"></p>
        </div>

        <div class=\"card\">
          <h2>Local Models On Disk</h2>
          <p>Apply or remove models stored under <code>/data/hf_cache/models</code>.</p>
          <table>
            <thead>
              <tr>
                <th>Local Name</th>
                <th>Source Model</th>
                <th>Revision</th>
                <th>Size</th>
                <th>Downloaded</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody id=\"models_tbody\"></tbody>
          </table>
          <p class=\"msg\" id=\"models_msg\"></p>
        </div>
      </div>

      <div>
        <div class=\"card\">
          <h2>Model ID Catalog</h2>
          <p>Search, dropdown-select, or type. Press <strong>Tab</strong> in model fields to autocomplete from this list.</p>
          <label>Search / Type Model ID
            <input id=\"catalog_search\" list=\"catalog_datalist\" placeholder=\"Start typing model id...\" />
          </label>
          <datalist id=\"catalog_datalist\"></datalist>
          <label style=\"margin-top:8px;\">Dropdown List
            <select id=\"catalog_select\" size=\"14\"></select>
          </label>
          <div class=\"row-actions\" style=\"margin-top:10px;\">
            <button id=\"catalog_use_pull\">Use For Pull</button>
            <button id=\"catalog_use_apply\" class=\"secondary\">Use For Apply</button>
            <button id=\"catalog_use_both\" class=\"secondary\">Use For Both</button>
            <button id=\"catalog_use_lmstudio\" class=\"secondary\">Use For LM Studio</button>
          </div>
          <p class=\"msg\" id=\"catalog_msg\"></p>
          <p class=\"tip\">Tip: `Tab` in `Pull Model` or `Apply Hub Model` autofills the closest catalog match.</p>
        </div>

        <div class=\"card\">
          <h2>LM Studio Bridge</h2>
          <p>Send exact Hugging Face model URLs into the LM Studio download API on <a href=\"http://localhost:40001\" target=\"_blank\" rel=\"noopener\">port 40001</a>.</p>
          <div class=\"kv\" style=\"grid-template-columns: 120px 1fr;\">
            <div class=\"k\">API</div><div class=\"v\" id=\"lmstudio_api_url\">-</div>
            <div class=\"k\">Status</div><div class=\"v\" id=\"lmstudio_status\">-</div>
            <div class=\"k\">Models</div><div class=\"v\" id=\"lmstudio_model_count\">-</div>
          </div>
          <label style=\"margin-top:10px;\">Hugging Face URL or Repo ID
            <input id=\"lmstudio_model_ref\" list=\"catalog_datalist\" placeholder=\"https://huggingface.co/owner/model or owner/model\" />
          </label>
          <div class=\"row-actions\" style=\"margin-top:10px;\">
            <button id=\"lmstudio_download_btn\">Download To LM Studio</button>
            <button id=\"lmstudio_use_catalog\" class=\"secondary\">Use Catalog Selection</button>
          </div>
          <p class=\"msg\" id=\"lmstudio_msg\"></p>
          <div id=\"lmstudio_models\" class=\"tip\"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const el = (id) => document.getElementById(id);
    let catalogIds = [];
    let filteredCatalog = [];

    function toHfUrl(value) {
      const trimmed = (value || '').trim();
      if (!trimmed) return '';
      if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) return trimmed;
      return `https://huggingface.co/${trimmed}`;
    }

    async function api(path, opts = {}) {
      const res = await fetch(path, {
        headers: { 'Content-Type': 'application/json' },
        ...opts,
      });
      let data = {};
      try { data = await res.json(); } catch (_) {}
      if (!res.ok) throw new Error(data.detail || data.message || `Request failed (${res.status})`);
      return data;
    }

    function firstCatalogMatch(query) {
      const q = (query || '').trim().toLowerCase();
      if (!q || !catalogIds.length) return null;

      const exact = catalogIds.find((m) => m.toLowerCase() === q);
      if (exact) return exact;

      const starts = catalogIds.find((m) => m.toLowerCase().startsWith(q));
      if (starts) return starts;

      return catalogIds.find((m) => m.toLowerCase().includes(q)) || null;
    }

    function renderCatalogOptions(query = '') {
      const q = query.trim().toLowerCase();
      filteredCatalog = !q
        ? [...catalogIds]
        : catalogIds.filter((m) => m.toLowerCase().includes(q));

      const select = el('catalog_select');
      const datalist = el('catalog_datalist');
      select.innerHTML = '';
      datalist.innerHTML = '';

      const listForSelect = filteredCatalog.slice(0, 300);
      for (const modelId of listForSelect) {
        const option = document.createElement('option');
        option.value = modelId;
        option.textContent = modelId;
        select.appendChild(option);
      }

      const listForData = (filteredCatalog.length ? filteredCatalog : catalogIds).slice(0, 300);
      for (const modelId of listForData) {
        const option = document.createElement('option');
        option.value = modelId;
        datalist.appendChild(option);
      }

      const count = filteredCatalog.length;
      el('catalog_msg').textContent = `${count} match(es) in catalog`;
    }

    function resolveCatalogChoice() {
      const typed = el('catalog_search').value.trim();
      if (typed) {
        return firstCatalogMatch(typed) || typed;
      }
      return el('catalog_select').value.trim();
    }

    function setModelField(fieldId, modelId) {
      if (!modelId) return;
      el(fieldId).value = modelId;
    }

    function wireTabAutocomplete(inputId) {
      const input = el(inputId);
      input.addEventListener('keydown', (event) => {
        if (event.key !== 'Tab' || event.shiftKey) return;

        const current = input.value.trim();
        if (!current) return;

        const match = firstCatalogMatch(current);
        if (match && match.toLowerCase() !== current.toLowerCase()) {
          event.preventDefault();
          input.value = match;

          el('catalog_search').value = match;
          renderCatalogOptions(match);
          el('catalog_select').value = match;
        }
      });

      input.addEventListener('input', () => {
        if (!catalogIds.length) return;
        const q = input.value.trim();
        if (!q) return;
        el('catalog_search').value = q;
        renderCatalogOptions(q);
      });
    }

    async function loadCatalog() {
      try {
        const data = await api('/admin/model-catalog');
        catalogIds = Array.isArray(data.models) ? data.models : [];
        renderCatalogOptions('');
      } catch (err) {
        el('catalog_msg').textContent = String(err);
      }
    }

    function renderLmstudioModels(models) {
      const target = el('lmstudio_models');
      if (!Array.isArray(models) || !models.length) {
        target.textContent = 'No LM Studio API models reported yet.';
        return;
      }

      const labels = models.slice(0, 8).map((m) =>
        m.key || m.display_name || m.id || m.model || JSON.stringify(m)
      );
      const suffix = models.length > 8 ? ` (+${models.length - 8} more)` : '';
      target.textContent = labels.join(', ') + suffix;
    }

    function setLmstudioStatus(data) {
      el('lmstudio_api_url').textContent = data.api_url || '-';
      el('lmstudio_status').textContent = data.reachable ? 'reachable' : 'offline';
      el('lmstudio_model_count').textContent = data.model_count ?? 0;
      renderLmstudioModels(data.models || []);
    }

    function setStatus(data) {
      const s = data.status + (data.loading_model ? ' (loading...)' : '');
      el('svc_status').textContent = s;
      el('active_model').textContent = data.active_model || '-';
      el('target_model').textContent = data.target_model || '-';
      el('device').textContent = data.device || '-';
      el('loaded_at').textContent = data.last_loaded_at || '-';

      const pull = data.pull || {};
      const pullText = pull.in_progress
        ? `in progress: ${pull.target || '-'}`
        : (pull.message || 'idle');
      el('pull_state').textContent = pullText;
      el('status_error').textContent = data.error || pull.error || '';

      const st = data.settings || {};
      if (document.activeElement !== el('set_max_new_tokens')) el('set_max_new_tokens').value = st.max_new_tokens ?? 128;
      if (document.activeElement !== el('set_temperature')) el('set_temperature').value = st.temperature ?? 0.7;
      if (document.activeElement !== el('set_top_p')) el('set_top_p').value = st.top_p ?? 0.9;
      if (document.activeElement !== el('set_repetition_penalty')) el('set_repetition_penalty').value = st.repetition_penalty ?? 1.1;

      el('pull_btn').disabled = !!pull.in_progress;
      el('apply_hub_btn').disabled = !!data.loading_model;
    }

    function renderModels(models) {
      const tbody = el('models_tbody');
      tbody.innerHTML = '';

      if (!models.length) {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td colspan=\"6\">No local models yet. Use Pull Model above.</td>`;
        tbody.appendChild(tr);
        return;
      }

      for (const m of models) {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td>${m.label}${m.active ? '<span class=\"chip\">ACTIVE</span>' : ''}</td>
          <td>${m.model_id || '-'}</td>
          <td>${m.revision || '-'}</td>
          <td>${m.size_human || '-'}</td>
          <td>${m.downloaded_at || '-'}</td>
          <td>
            <div class=\"row-actions\">
              <button class=\"secondary\" data-apply=\"${m.folder}\">Apply</button>
              <button class=\"danger\" data-remove=\"${m.folder}\" ${m.active ? 'disabled' : ''}>Remove</button>
            </div>
          </td>
        `;
        tbody.appendChild(tr);
      }

      tbody.querySelectorAll('button[data-apply]').forEach((b) => {
        b.addEventListener('click', async () => {
          const folder = b.getAttribute('data-apply');
          try {
            const out = await api('/admin/apply', {
              method: 'POST',
              body: JSON.stringify({ source_kind: 'local', value: folder }),
            });
            el('models_msg').textContent = out.message || 'Apply started';
            refreshAll();
          } catch (err) {
            el('models_msg').textContent = String(err);
          }
        });
      });

      tbody.querySelectorAll('button[data-remove]').forEach((b) => {
        b.addEventListener('click', async () => {
          const folder = b.getAttribute('data-remove');
          if (!confirm(`Remove local model ${folder}?`)) return;
          try {
            const out = await api(`/admin/models/${encodeURIComponent(folder)}`, { method: 'DELETE' });
            el('models_msg').textContent = out.message || 'Removed';
            refreshAll();
          } catch (err) {
            el('models_msg').textContent = String(err);
          }
        });
      });
    }

    async function refreshAll() {
      try {
        const [status, models, lmstudio] = await Promise.all([
          api('/admin/status'),
          api('/admin/models'),
          api('/admin/lmstudio/status'),
        ]);
        setStatus(status);
        renderModels(models.models || []);
        setLmstudioStatus(lmstudio);
      } catch (err) {
        el('status_error').textContent = String(err);
      }
    }

    el('catalog_search').addEventListener('input', () => {
      renderCatalogOptions(el('catalog_search').value);
    });

    el('catalog_select').addEventListener('change', () => {
      const picked = el('catalog_select').value;
      if (!picked) return;
      el('catalog_search').value = picked;
    });

    el('catalog_use_pull').addEventListener('click', () => {
      const picked = resolveCatalogChoice();
      if (!picked) {
        el('catalog_msg').textContent = 'Pick or type a model id first.';
        return;
      }
      setModelField('pull_model_id', picked);
      el('catalog_msg').textContent = `Set pull model to ${picked}`;
    });

    el('catalog_use_apply').addEventListener('click', () => {
      const picked = resolveCatalogChoice();
      if (!picked) {
        el('catalog_msg').textContent = 'Pick or type a model id first.';
        return;
      }
      setModelField('apply_hub_id', picked);
      el('catalog_msg').textContent = `Set apply model to ${picked}`;
    });

    el('catalog_use_both').addEventListener('click', () => {
      const picked = resolveCatalogChoice();
      if (!picked) {
        el('catalog_msg').textContent = 'Pick or type a model id first.';
        return;
      }
      setModelField('pull_model_id', picked);
      setModelField('apply_hub_id', picked);
      el('catalog_msg').textContent = `Set pull/apply model to ${picked}`;
    });

    el('catalog_use_lmstudio').addEventListener('click', () => {
      const picked = resolveCatalogChoice();
      if (!picked) {
        el('catalog_msg').textContent = 'Pick or type a model id first.';
        return;
      }
      setModelField('lmstudio_model_ref', toHfUrl(picked));
      el('catalog_msg').textContent = `Set LM Studio source to ${toHfUrl(picked)}`;
    });

    el('lmstudio_use_catalog').addEventListener('click', () => {
      const picked = resolveCatalogChoice();
      if (!picked) {
        el('lmstudio_msg').textContent = 'Pick or type a catalog model first.';
        return;
      }
      el('lmstudio_model_ref').value = toHfUrl(picked);
      el('lmstudio_msg').textContent = `Prepared ${toHfUrl(picked)} for LM Studio`;
    });

    el('lmstudio_download_btn').addEventListener('click', async () => {
      const model = el('lmstudio_model_ref').value.trim();
      if (!model) {
        el('lmstudio_msg').textContent = 'Enter a Hugging Face URL or repo id.';
        return;
      }

      el('lmstudio_msg').textContent = 'Submitting download to LM Studio...';
      try {
        const out = await api('/admin/lmstudio/download', {
          method: 'POST',
          body: JSON.stringify({ model }),
        });
        const jobId = out.job_id ? ` job ${out.job_id}` : '';
        el('lmstudio_msg').textContent = `LM Studio accepted download request.${jobId}`;
        refreshAll();
      } catch (err) {
        el('lmstudio_msg').textContent = String(err);
      }
    });

    wireTabAutocomplete('catalog_search');
    wireTabAutocomplete('pull_model_id');
    wireTabAutocomplete('apply_hub_id');
    wireTabAutocomplete('lmstudio_model_ref');

    el('pull_btn').addEventListener('click', async () => {
      const model_id = el('pull_model_id').value.trim();
      const revision = el('pull_revision').value.trim() || null;
      if (!model_id) {
        el('pull_msg').textContent = 'Enter a model id.';
        return;
      }
      el('pull_msg').textContent = 'Starting pull...';
      try {
        const out = await api('/admin/pull', {
          method: 'POST',
          body: JSON.stringify({ model_id, revision }),
        });
        el('pull_msg').textContent = out.message || 'Pull started';
        refreshAll();
      } catch (err) {
        el('pull_msg').textContent = String(err);
      }
    });

    el('apply_hub_btn').addEventListener('click', async () => {
      const value = el('apply_hub_id').value.trim();
      if (!value) {
        el('apply_hub_msg').textContent = 'Enter a hub model id.';
        return;
      }
      el('apply_hub_msg').textContent = 'Starting apply...';
      try {
        const out = await api('/admin/apply', {
          method: 'POST',
          body: JSON.stringify({ source_kind: 'hub', value }),
        });
        el('apply_hub_msg').textContent = out.message || 'Apply started';
        refreshAll();
      } catch (err) {
        el('apply_hub_msg').textContent = String(err);
      }
    });

    el('save_settings_btn').addEventListener('click', async () => {
      const payload = {
        max_new_tokens: Number(el('set_max_new_tokens').value),
        temperature: Number(el('set_temperature').value),
        top_p: Number(el('set_top_p').value),
        repetition_penalty: Number(el('set_repetition_penalty').value),
      };
      el('settings_msg').textContent = 'Saving settings...';
      try {
        const out = await api('/admin/settings', {
          method: 'POST',
          body: JSON.stringify(payload),
        });
        el('settings_msg').textContent = out.message || 'Saved';
        refreshAll();
      } catch (err) {
        el('settings_msg').textContent = String(err);
      }
    });

    loadCatalog();
    refreshAll();
    setInterval(refreshAll, 4000);
  </script>
</body>
</html>
"""
base_app = FastAPI(title="Hugging Face Local Manager")


@base_app.get("/", response_class=HTMLResponse)
def admin_home() -> str:
    return ADMIN_HTML


@base_app.get("/admin/status")
def admin_status() -> dict:
    return manager.status_payload()


@base_app.get("/admin/models")
def admin_models() -> dict:
    return {"models": manager.local_models()}


@base_app.get("/admin/model-catalog")
def admin_model_catalog() -> dict:
    return {"models": load_model_catalog()}


@base_app.get("/admin/lmstudio/status")
def admin_lmstudio_status() -> dict:
    try:
        _, data = call_lmstudio("GET", "/api/v1/models")
        models = data.get("models", []) or data.get("data", [])
        return {
            "reachable": True,
            "api_url": LMSTUDIO_URL,
            "browser_url": LMSTUDIO_BROWSER_URL,
            "model_count": len(models),
            "models": models,
            "raw": data,
        }
    except HTTPException as exc:
        return {
            "reachable": False,
            "api_url": LMSTUDIO_URL,
            "browser_url": LMSTUDIO_BROWSER_URL,
            "model_count": 0,
            "models": [],
            "error": exc.detail,
        }


@base_app.post("/admin/lmstudio/download")
def admin_lmstudio_download(req: LMStudioDownloadRequest) -> dict:
    normalized = normalize_lmstudio_model_ref(req.model)
    _, data = call_lmstudio("POST", "/api/v1/models/download", {"model": normalized})
    if "jobId" in data and "job_id" not in data:
        data["job_id"] = data["jobId"]
    data["normalized_model"] = normalized
    return data


@base_app.get("/admin/lmstudio/download-status/{job_id}")
def admin_lmstudio_download_status(job_id: str) -> dict:
    _, data = call_lmstudio("GET", f"/api/v1/models/download/status/{job_id}")
    return data


@base_app.post("/admin/pull")
def admin_pull(req: PullRequest) -> dict:
    ok, msg = manager.start_pull(req.model_id, req.revision.strip() if req.revision else None)
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


@base_app.post("/admin/apply")
def admin_apply(req: ApplyRequest) -> dict:
    ok, msg = manager.start_apply(req.source_kind, req.value)
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


@base_app.post("/admin/settings")
def admin_settings(req: SettingsRequest) -> dict:
    manager.update_settings(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
    )
    return {"ok": True, "message": "Settings updated"}


@base_app.delete("/admin/models/{folder}")
def admin_remove_model(folder: str) -> dict:
    ok, msg = manager.remove_local_model(folder)
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


chat_demo = gr.ChatInterface(
    fn=chat,
    title="Hugging Face Chat",
    description="Managed from /.",
)
chat_demo.queue(default_concurrency_limit=2)

app = gr.mount_gradio_app(base_app, chat_demo, path="/chat")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)

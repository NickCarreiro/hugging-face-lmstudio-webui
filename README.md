# Hugging Face WebUI (Docker)

This folder runs an isolated Hugging Face service on port `8010`.

- Admin / management page: `/`
- Chat interface: `/chat`

## What Admin Can Do

- Pull models from Hugging Face Hub onto local disk.
- List local models stored on this machine.
- Apply a local model or apply a Hub model directly.
- Update generation settings (`max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`).
- Remove local models (except the currently active one).
- Use the side catalog dropdown/search to pick model IDs.
- Type model IDs with autocomplete and `Tab` completion in pull/apply fields.
- Bridge exact Hugging Face URLs into LM Studio downloads on port `40001`.

## Model Catalog

- Catalog source file: `./model_catalog.txt`
- One model id per line.
- Changes take effect after container restart.

## Start

```bash
cp .env.example .env
docker compose up -d --build
```

## Access

- Local admin: http://localhost:8010
- Local chat: http://localhost:8010/chat
- Remote from another machine: http://<server-ip>:8010

## Manage

```bash
docker compose ps
docker compose logs -f --tail=200
docker compose restart

docker compose down
```

## Notes

- Model files are cached in `./data/hf_cache`.
- Use the admin page to switch model and token settings at runtime.
- You can still set startup defaults in `.env` (`HF_MODEL_ID`, `MAX_NEW_TOKENS`).
- LM Studio integration expects a reachable LM Studio HTTP endpoint, defaulting to `host.docker.internal:40001`.
- You can override the LM Studio endpoints in `.env` with `LMSTUDIO_URL` and `LMSTUDIO_BROWSER_URL`.

# pytorch-llm-chatbot

A production-level AI chatbot built with PyTorch, Hugging Face Transformers, and FastAPI. Features real-time token streaming, per-session memory, rate limiting, and a clean dark UI.

Built as a hands-on learning project to develop production ML/LLM engineering skills.

## Features

Streaming responses — tokens stream in real time via Server-Sent Events (SSE), like ChatGPT
- Per-session memory — each user gets isolated conversation history
- Auto session cleanup — background scheduler purges stale sessions every 15 minutes
-Rate limiting — 10 requests/minute per IP to protect the model
-Input validation— Pydantic schemas enforce clean, safe inputs at the API boundary
-Structured error handling— typed error responses, no raw exceptions exposed to clients
-Interactive API docs— auto-generated Swagger UI at `/docs`
-Clean frontend— minimal dark chat UI served directly from FastAPI

## Tech Stack

| Layer | Technology |
|---|---|
| Model | DialoGPT-Medium (Microsoft) via Hugging Face |
| Framework | PyTorch |
| API | FastAPI + Uvicorn |
| Streaming | SSE (sse-starlette) |
| Scheduling | APScheduler |
| Rate Limiting | SlowAPI |
| Validation | Pydantic v2 |

## Project Structure

pytorch-llm-chatbot/
├── app/
│   ├── main.py              # FastAPI app, lifespan, scheduler
│   ├── errors.py            # Global exception handlers
│   ├── limiter.py           # Rate limiter setup
│   ├── routes/
│   │   └── chat.py          # All API endpoints
│   ├── schemas/
│   │   └── chat.py          # Pydantic request/response models
│   └── static/
│       └── index.html       # Chat frontend
├── model/
│   ├── engine.py            # Model loading, inference, streaming, session store
│   └── config.py            # Hyperparameters and model config
├── run.py                   # App entry point
├── requirements.txt
└── .env                     # Environment variables (not committed)

Quickstart

1. Clone and set up environment

git clone link
cd pytorch-llm-chatbot

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt

2. Create `.env` file
env
APP_ENV=development
MODEL_NAME=microsoft/DialoGPT-medium
MAX_NEW_TOKENS=200


### 3. Run the server
bash
python run.py

### 4. Open in browser

http://localhost:8000

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Health check — model status and device |
| `POST` | `/api/v1/chat` | Standard chat — returns full response |
| `POST` | `/api/v1/chat/stream` | Streaming chat — returns tokens via SSE |
| `POST` | `/api/v1/reset` | Clear conversation history for a session |
| `GET` | `/api/v1/sessions` | List active sessions (dev only) |
| `POST` | `/api/v1/cleanup` | Manually trigger stale session cleanup |
| `GET` | `/docs` | Interactive Swagger UI |

### Example request
bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!", "session_id": "user_123"}'

json
{
  "response": "Hello! How are you doing today?",
  "session_id": "user_123",
  "status": "success"
}
## Architecture


Client Request
     │
     ▼
FastAPI (rate limit + input validation)
     │
     ▼
ChatEngine.generate() / generate_stream()
     │
     ├── SessionStore  →  per-user conversation history
     │
     ├── _build_input()  →  tokenize + concatenate history
     │
     └── model.generate()  →  DialoGPT inference (CPU/GPU)
          │
          ▼ (streaming)
     TextIteratorStreamer  →  background thread  →  SSE to client

## Key Implementation Details

**Why `@torch.no_grad()`?**
Disables autograd graph during inference — saves ~30% memory and speeds up generation since gradients are only needed during training.

**Why background thread for streaming?**
`model.generate()` is a blocking call. Running it in a thread keeps FastAPI's async event loop free to handle other requests simultaneously.

**Why singleton engine pattern?**
Model weights (~350MB) load once at startup and are reused across all requests. Loading per-request would take 5-10 seconds per call.

**Multi-turn memory mechanism:**
No special memory module — the full conversation history is concatenated into one token sequence and fed to the model on every turn. The model sees all previous context and predicts what comes next.

---

## Configuration

All hyperparameters live in `model/config.py`:

```python
model_name: str = "microsoft/DialoGPT-medium"
max_new_tokens: int = 200
max_history_turns: int = 5
temperature: float = 0.7      # creativity: lower = focused, higher = random
top_p: float = 0.9            # nucleus sampling threshold
top_k: int = 50               # vocabulary filter at each step
do_sample: bool = True        # enables probabilistic sampling
```

---

## Requirements

- Python 3.10+
- PyTorch 2.x
- CUDA-capable GPU (optional — runs on CPU, slower)

---

## Future Improvements

- [ ] Fine-tune on custom domain data with LoRA
- [ ] Add authentication (API keys per user)
- [ ] Replace DialoGPT with a stronger base model (e.g. Mistral, LLaMA)
- [ ] Add Redis for persistent session storage
- [ ] Dockerize for deployment
- [ ] Add RAG (Retrieval Augmented Generation) for knowledge grounding

---

## Author

Built by **Vaibhav** as part of a deep PyTorch / LLM engineering learning path.

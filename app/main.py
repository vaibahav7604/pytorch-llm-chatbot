# app/main.py
from fastapi import FastAPI
from contextlib import asynccontextmanager
from apscheduler.schedulers.background import BackgroundScheduler
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler
from app.routes.chat import router
from app.errors import register_exception_handlers
from app.limiter import limiter
from model.engine import engine
from fastapi.staticfiles import StaticFiles

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)
scheduler = BackgroundScheduler()

def scheduled_cleanup():
    logger.info("Scheduled cleanup triggered")
    engine.cleanup()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up... loading model")
    engine.load()
    scheduler.add_job(
        scheduled_cleanup,
        trigger="interval",
        minutes=15,
        id="session_cleanup"
    )
    scheduler.start()
    logger.info("Background scheduler started")
    logger.info("Model ready — API is live")
    yield
    scheduler.shutdown(wait=False)
    logger.info("Shutting down")


app = FastAPI(
    title="AI Chatbot API",
    description="Production chatbot powered by DialoGPT",
    version="1.0.0",
    lifespan=lifespan
)
# add this line after app is created, before include_router
app.mount("/static", StaticFiles(directory="app/static"), name="static")

from fastapi.responses import FileResponse
@app.get("/")
async def root():
    return FileResponse("app/static/index.html")

# Attach limiter and its error handler to app
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

register_exception_handlers(app)
app.include_router(router, prefix="/api/v1")
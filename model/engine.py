# model/engine.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
# add these two lines with your existing imports
from transformers import TextIteratorStreamer
from threading import Thread
from model.config import config
import logging
import time

logger = logging.getLogger(__name__)


class SessionStore:
    """Manages conversation history per session."""

    def __init__(self):
        self.sessions: dict[str, dict] = {}
        # dict structure per session:
        # {
        #   "history": [tensor, tensor, ...],
        #   "last_active": timestamp
        # }

    def get_history(self, session_id: str) -> list:
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "history": [],
                "last_active": time.time()
            }
        self.sessions[session_id]["last_active"] = time.time()
        return self.sessions[session_id]["history"]

    def reset(self, session_id: str):
        if session_id in self.sessions:
            self.sessions[session_id]["history"] = []
            logger.info(f"History cleared for session: {session_id}")

    def cleanup_stale(self, max_age_seconds: int = 1800):
        """Remove sessions inactive for more than max_age_seconds (default 30 min)."""
        now = time.time()
        stale = [
            sid for sid, data in self.sessions.items()
            if now - data["last_active"] > max_age_seconds
        ]
        for sid in stale:
            del self.sessions[sid]
            logger.info(f"Cleaned up stale session: {sid}")
        if stale:
            logger.info(f"Total sessions after cleanup: {len(self.sessions)}")


class ChatEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.store = SessionStore()
        logger.info(f"ChatEngine initialized on device: {self.device}")

    def load(self):
        logger.info(f"Loading model: {config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Model loaded successfully")

    def _build_input(self, session_id: str, user_message: str):
        history = self.store.get_history(session_id)

        new_input = self.tokenizer.encode(
            user_message + self.tokenizer.eos_token,
            return_tensors="pt"
        )
        history.append(new_input)

        # Trim history to max turns
        if len(history) > config.max_history_turns * 2:
            self.store.sessions[session_id]["history"] = history[-(config.max_history_turns * 2):]
            history = self.store.sessions[session_id]["history"]

        bot_input = torch.cat(history, dim=-1).to(self.device)
        attention_mask = torch.ones_like(bot_input).to(self.device)
        return bot_input, attention_mask

    @torch.no_grad()
    def generate(self, session_id: str, user_message: str) -> str:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call engine.load() first.")

        bot_input, attention_mask = self._build_input(session_id, user_message)

        output = self.model.generate(
            bot_input,
            attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            do_sample=config.do_sample,
            pad_token_id=config.pad_token_id,
        )

        response_ids = output[:, bot_input.shape[-1]:]
        response = self.tokenizer.decode(response_ids[0], skip_special_tokens=True)

        history = self.store.get_history(session_id)
        history.append(response_ids)

        return response
    def generate_stream(self, session_id: str, user_message: str):

        if self.model is None:
            raise RuntimeError("Model not loaded. Call engine.load() first.")

        bot_input, attention_mask = self._build_input(session_id, user_message)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        generation_kwargs = dict(
            input_ids=bot_input,
            attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            do_sample=config.do_sample,
            pad_token_id=config.pad_token_id,
            streamer=streamer,
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        full_response = ""
        for token in streamer:
            full_response += token
            yield token

        # Store complete response in history after streaming finishes
        response_ids = self.tokenizer.encode(
            full_response,
            return_tensors="pt"
        )
        history = self.store.get_history(session_id)
        history.append(response_ids)

        thread.join()


    def reset(self, session_id: str):
        self.store.reset(session_id)

    def cleanup(self):
        self.store.cleanup_stale()


engine = ChatEngine()
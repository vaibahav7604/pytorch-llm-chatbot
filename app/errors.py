# app/errors.py
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
import logging

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI):

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Handles Pydantic validation failures — bad input from client."""
        errors = []
        for error in exc.errors():
            errors.append({
                "field": " → ".join(str(e) for e in error["loc"]),
                "issue": error["msg"]
            })
        logger.warning(f"Validation error: {errors}")
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "type": "validation_error",
                "details": errors
            }
        )

    @app.exception_handler(RuntimeError)
    async def runtime_error_handler(request: Request, exc: RuntimeError):
        """Handles model not loaded or internal engine failures."""
        logger.error(f"Runtime error: {exc}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "type": "service_unavailable",
                "detail": str(exc)
            }
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception):
        """Catch-all for unexpected failures."""
        logger.error(f"Unexpected error: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "type": "internal_error",
                "detail": "Something went wrong. Please try again."
                # Never expose raw exception to client in production
            }
        )
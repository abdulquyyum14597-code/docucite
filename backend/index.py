"""Vercel entry point: Vercel's FastAPI runtime looks for an `app` in index.py."""

from app.main import app

__all__ = ["app"]

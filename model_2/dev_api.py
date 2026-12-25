"""dev_api.py - tiny FastAPI app for testing the Model 2 route on its own.
Run:  uvicorn dev_api:app --port 8000"""
from fastapi import FastAPI

from model2_api import router

app = FastAPI(title="OraCare Model 2 (dev)")
app.include_router(router)
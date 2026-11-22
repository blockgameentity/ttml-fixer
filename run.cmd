@echo off
echo remember creating venv and activating it before running this script!
cd backend
uv run uvicorn ttml_fixer.main:app --host 127.0.0.1 --port 8000 --reload

@echo off
cd /d "%~dp0"
uv run --group nuitka python build_nuitka.py %*

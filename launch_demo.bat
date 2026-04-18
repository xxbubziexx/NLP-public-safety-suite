@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
streamlit run demo_app.py

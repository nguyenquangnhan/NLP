@echo off
chcp 65001 >nul
echo ============================================================
echo   KHOI DONG WEB DEMO - YOUTUBE NLP ANALYZER (PHOBERT + RAG)
echo ============================================================
cd /d "%~dp0"
set PY_EXE=C:\Users\nguye\AppData\Local\Programs\Python\Python312\python.exe
if not exist "%PY_EXE%" set PY_EXE=python

"%PY_EXE%" -m streamlit run app.py
pause

@echo off
rem ==========================================================================
rem  Tradutor de LIBRAS - abre o programa (use sempre que quiser usar)
rem ==========================================================================
title Tradutor de LIBRAS
cd /d "%~dp0libras_tradutor"

if not exist ".venv\Scripts\pythonw.exe" (
    echo.
    echo O programa ainda nao foi instalado.
    echo De dois cliques em "1 - Instalar.bat" primeiro.
    echo.
    pause
    exit /b 1
)

echo Abrindo o Tradutor de LIBRAS... aguarde alguns segundos.
start "" ".venv\Scripts\pythonw.exe" main.py

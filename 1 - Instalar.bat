@echo off
rem ==========================================================================
rem  Tradutor de LIBRAS - Instalador (rodar so na primeira vez)
rem  Cria um ambiente Python dentro da pasta do programa e instala os
rem  componentes necessarios. Precisa de internet e do Python 3.12 instalado.
rem ==========================================================================
title Tradutor de LIBRAS - Instalacao
cd /d "%~dp0libras_tradutor"

echo ==========================================================
echo    TRADUTOR DE LIBRAS - INSTALACAO
echo ==========================================================
echo.

rem ---- 1. Procura o Python (de preferencia a versao 3.12)
set "PY="
where py >nul 2>nul && py -3.12 --version >nul 2>nul && set "PY=py -3.12"
if defined PY goto achou
where py >nul 2>nul && py -3 --version >nul 2>nul && set "PY=py -3"
if defined PY goto achou
python --version >nul 2>nul && set "PY=python"
if defined PY goto achou

echo [PROBLEMA] O Python nao foi encontrado neste computador.
echo.
echo Siga o PASSO 1 do arquivo "COMO USAR.txt" para instalar o Python 3.12
echo e depois de dois cliques neste instalador novamente.
echo.
echo Vou abrir a pagina de download do Python para voce...
start "" "https://www.python.org/downloads/release/python-31210/"
echo.
pause
exit /b 1

:achou
echo Python encontrado:
%PY% --version
echo.

rem ---- 2. Cria o ambiente (ou recria, se a pasta foi movida e ele quebrou)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys" >nul 2>nul
    if errorlevel 1 (
        echo O ambiente antigo nao funciona mais - a pasta foi movida? Recriando...
        rmdir /s /q ".venv"
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Preparando o ambiente do programa...
    %PY% -m venv .venv
    if errorlevel 1 goto erro_venv
)

rem ---- 3. Instala os componentes
echo.
echo Instalando os componentes. Isso pode levar de 5 a 20 minutos,
echo dependendo da internet. NAO feche esta janela.
echo.
".venv\Scripts\python.exe" -m pip install --upgrade pip --disable-pip-version-check
".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto erro_pip

echo.
echo ==========================================================
echo    INSTALACAO CONCLUIDA COM SUCESSO!
echo ==========================================================
echo.
echo Agora feche esta janela e de dois cliques em
echo "2 - Abrir Tradutor.bat" para usar o programa.
echo.
pause
exit /b 0

:erro_venv
echo.
echo [PROBLEMA] Nao foi possivel preparar o ambiente do programa.
echo Reinstale o Python 3.12 marcando a opcao "Add python.exe to PATH"
echo e tente novamente.
echo.
pause
exit /b 1

:erro_pip
echo.
echo [PROBLEMA] A instalacao dos componentes falhou.
echo.
echo Possiveis causas:
echo  - Sem internet: verifique a conexao e rode este instalador de novo.
echo  - Versao do Python muito nova: instale o Python 3.12 - PASSO 1 do
echo    arquivo "COMO USAR.txt" - e rode este instalador de novo.
echo  - Erro mencionando "Long Path": a pasta esta em um caminho muito
echo    longo. Mova a pasta "tradutor-libras" para C:\ e rode de novo.
echo.
pause
exit /b 1

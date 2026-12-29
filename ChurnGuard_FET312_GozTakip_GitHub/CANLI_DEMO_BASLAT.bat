@echo off
REM Canli Bakis Demosu - FET312 ChurnGuard
REM Cift tiklayin: eksik paketleri kurar (yalnizca ilk seferde), sonra programi acar.
cd /d "%~dp0"
title Canli Bakis Demosu
echo ============================================================
echo   FET312 ChurnGuard - Canli Bakis Demosu
echo ============================================================

REM Python 3.10 (yoksa 3.11, 3.12) aranir: MediaPipe bu surumleri destekler
set PY=
for %%V in (3.10 3.11 3.12) do if not defined PY (py -%%V --version >nul 2>&1 && set "PY=py -%%V")
if not defined PY (python -c "import sys; sys.exit(0 if (3,9)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set PY=python)
if not defined PY (
    echo Uygun Python bulunamadi ^(3.10, 3.11 veya 3.12 gerekli^).
    echo Kurmak icin bu pencereyi kapatip bir komut penceresinde su komutu calistirin:
    echo     winget install -e --id Python.Python.3.10
    echo Sonra bu dosyaya tekrar cift tiklayin.
    pause
    exit /b 1
)
echo Kullanilan Python: %PY%

%PY% -c "import torch, torchvision, cv2, mediapipe, numpy" >nul 2>&1
if errorlevel 1 (
    echo Gerekli paketler kuruluyor. Ilk seferde internet hizina gore birkac dakika surebilir...
    %PY% -m pip install --upgrade pip
    %PY% -m pip install torch torchvision mediapipe opencv-python numpy pygame
)
%PY% -c "import pygame" >nul 2>&1
if errorlevel 1 %PY% -m pip install pygame

echo.
echo Program aciliyor... (kamera izni istenirse izin verin)
%PY% 06_canli_demo.py
if errorlevel 1 (
    echo.
    echo Bir hata olustu. Yukaridaki mesaji kontrol edin.
    pause
)

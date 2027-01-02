@echo off
REM Kisisel Ince Ayar - FET312 ChurnGuard
REM Cift tiklayin: eksik paketleri kurar (yalnizca ilk seferde), sonra programi acar.
cd /d "%~dp0"
title Kisisel Ince Ayar
echo ============================================================
echo   FET312 ChurnGuard - Kisisel Ince Ayar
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

%PY% -c "import torch, torchvision, cv2, mediapipe, numpy, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo Gerekli paketler kuruluyor. Ilk seferde internet hizina gore birkac dakika surebilir...
    %PY% -m pip install --upgrade pip
    %PY% -m pip install torch torchvision mediapipe opencv-python numpy pygame matplotlib
)
%PY% -c "import pygame" >nul 2>&1
if errorlevel 1 %PY% -m pip install pygame

echo.
echo Ince ayar basliyor (GPU ile birkac dakika surer)...
set YK=h
set /p YK=Birden fazla kisinin verisi varsa "yeni kisi" testi de yapilsin mi? (e/h, bos = h): 
if /i "%YK%"=="e" (
    %PY% 10_ince_ayar.py --yeni_kisi
) else (
    %PY% 10_ince_ayar.py
)
pause

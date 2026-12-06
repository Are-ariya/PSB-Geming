@echo off
REM ==================================================================
REM  Aplikasi Deteksi Pneumonia X-Ray (Transfer Learning + Grad-CAM)
REM  Klik dua kali file ini untuk menjalankan.
REM  Pertama kali: membuat lingkungan Python dan memasang paket
REM  (butuh internet, sekitar 5-15 menit). Berikutnya langsung jalan.
REM ==================================================================
setlocal
chcp 65001 >nul
cd /d "%~dp0"

REM ---- LOKASI DATASET: ubah baris ini bila folder X ada di tempat lain ----
set "DATASET_DIR=%~dp0X"

title Deteksi Pneumonia X-Ray
echo.
echo  ==============================================
echo   Deteksi Pneumonia X-Ray - Transfer Learning
echo  ==============================================
echo   Folder dataset : %DATASET_DIR%
echo.

REM ---- 1. Cari Python yang didukung TensorFlow (3.10 - 3.13) ----
set "PY="
for %%v in (3.12 3.11 3.10 3.13) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>&1 && set "PY=py -%%v"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo  [!] Python 3.10 - 3.13 tidak ditemukan.
  echo      Pasang Python 3.12 dari https://www.python.org/downloads/
  echo      dan centang "Add python.exe to PATH" saat instalasi.
  pause
  exit /b 1
)
echo  [1/3] Python ditemukan: %PY%

REM ---- 2. Buat virtual environment (sekali saja) ----
if not exist ".venv\Scripts\python.exe" (
  echo  [2/3] Membuat lingkungan Python di folder .venv ...
  %PY% -m venv .venv
  if errorlevel 1 goto :gagal
) else (
  echo  [2/3] Lingkungan Python sudah ada.
)

REM ---- 3. Pasang paket (sekali saja) ----
if not exist ".venv\paket_terpasang.txt" (
  echo  [3/3] Memasang paket: TensorFlow, OpenCV, scikit-learn, matplotlib ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :gagal
  echo ok> ".venv\paket_terpasang.txt"
) else (
  echo  [3/3] Paket sudah terpasang.
)

if not exist "%DATASET_DIR%" (
  echo.
  echo  [i] Folder dataset belum ditemukan. Pilih folder lewat tombol
  echo      "Pilih folder..." di Langkah 1 aplikasi.
)

echo.
echo  Membuka aplikasi... (jendela ini menampilkan log, jangan ditutup)
set "TF_CPP_MIN_LOG_LEVEL=2"
".venv\Scripts\python.exe" app_pneumonia.py "%DATASET_DIR%"
if errorlevel 1 goto :gagal
exit /b 0

:gagal
echo.
echo  [!] Terjadi kesalahan. Baca pesan di atas.
echo      Untuk memasang ulang paket, hapus folder .venv lalu jalankan lagi.
pause
exit /b 1

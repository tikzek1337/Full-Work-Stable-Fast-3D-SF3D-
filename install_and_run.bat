@echo off
chcp 65001 >nul
echo ========================================================
echo   Onyx 3D Asset Generator - Автоматическая Установка
echo ========================================================

IF NOT EXIST "venv" (
    echo [1/5] Создание виртуального окружения (venv)...
    python -m venv venv
)

echo [2/5] Активация окружения...
call venv\Scripts\activate.bat

echo [3/5] Обновление pip и установка PyTorch (CUDA)...
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo [4/5] Установка основных зависимостей и прокси...
pip install pysocks gradio pillow trimesh pyvista aspose-3d
pip install einops jaxtyping omegaconf transformers open_clip_torch numpy huggingface-hub rembg[gpu] pynanoinstantmeshes gpytoolbox

echo [5/5] Установка локальных расширений SF3D (может занять время)...
pip install ./sf3d_repo/stable-fast-3d-main/texture_baker/
pip install ./sf3d_repo/stable-fast-3d-main/uv_unwrapper/

echo.
echo ========================================================
echo Все установлено! Запускаю интерфейс...
echo ========================================================
python app.py
pause

@echo off
echo ============================================
echo   AgriDecision - Dashboard Web
echo ============================================
echo.

cd /d "%~dp0"

echo [1/3] Creation environnement virtuel...
if not exist venv python -m venv venv

echo [2/3] Installation des dependances...
call venv\Scripts\activate
pip install -r requirements.txt --quiet

echo [3/3] Lancement du serveur...
echo.
echo ============================================
echo   Ouvre ton navigateur sur :
echo   http://localhost:5000
echo ============================================
echo.
python app.py
pause

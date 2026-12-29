@echo off
setlocal enabledelayedexpansion

REM ==============================================================================
REM tkd-stream-poc | Orquestador Todo-en-Uno (Windows)
REM Uso:
REM   desplegar_todo.bat              -> Pruebas + commit/push + Modal + Health Check
REM   desplegar_todo.bat --retrain    -> Fuerza reentrenamiento de IA antes de subir
REM   desplegar_todo.bat --modal      -> Fuerza deploy en Modal
REM   desplegar_todo.bat --check-only -> Solo pruebas y health check en vivo
REM ==============================================================================

cd /d "%~dp0.."

set "FORCE_RETRAIN=0"
set "FORCE_MODAL=0"
set "CHECK_ONLY=0"

:parse_args
if "%~1"=="" goto done_args
if /i "%~1"=="--retrain" set "FORCE_RETRAIN=1"
if /i "%~1"=="--modal" set "FORCE_MODAL=1"
if /i "%~1"=="--check-only" set "CHECK_ONLY=1"
shift
goto parse_args
:done_args

set "PYTHON_BIN=%CD%\vision-worker\venv\Scripts\python.exe"
if not exist "%PYTHON_BIN%" set "PYTHON_BIN=python"

echo ======================================================================
echo   TKD STREAM POC - Despliegue y Verificacion Automatica (Windows)
echo ======================================================================

if "%CHECK_ONLY%"=="0" if "%FORCE_RETRAIN%"=="1" (
  echo.
  echo [1/5] Reentrenando TkdTemporalNet v2...
  pushd vision-worker
  "%PYTHON_BIN%" train_action_net.py --dataset ./dataset --labels ./dataset/labels.json --out models/tkd_action_net.pt --synthetic 360 --epochs 28
  if errorlevel 1 (
    popd
    echo [ERROR] Fallo el reentrenamiento.
    exit /b 1
  )
  popd
) else (
  echo [1/5] Saltando reentrenamiento (usa --retrain para forzar).
)

echo.
echo [2/5] Validando vision-worker (py_compile + test_detector.py)...
pushd vision-worker
"%PYTHON_BIN%" -m py_compile detector.py action_net.py wt_rules.py digit_ocr.py continuous_learner.py train_action_net.py modal_worker.py test_detector.py
if errorlevel 1 (
  popd
  echo [ERROR] Error de sintaxis en vision-worker.
  exit /b 1
)
"%PYTHON_BIN%" test_detector.py
if errorlevel 1 (
  popd
  echo [ERROR] Fallaron pruebas de vision-worker.
  exit /b 1
)
popd
echo   [OK] vision-worker validado.

where mvn >nul 2>nul
if %errorlevel%==0 (
  echo   -^> Validando event-broker (mvn test)...
  pushd event-broker
  call mvn test -B
  if errorlevel 1 (
    popd
    echo [ERROR] Fallo mvn test.
    exit /b 1
  )
  popd
  echo   [OK] event-broker validado.
)

where npm >nul 2>nul
if %errorlevel%==0 (
  echo   -^> Validando web-hud (npm run build)...
  pushd web-hud
  call npm run build
  if errorlevel 1 (
    popd
    echo [ERROR] Fallo npm run build.
    exit /b 1
  )
  popd
  echo   [OK] web-hud validado.
)

if "%CHECK_ONLY%"=="0" (
  echo.
  echo [3/5] Sincronizando Git con origin/main (Vercel + Render + CI)...
  git status --short
  set /p "COMMIT_MSG=Mensaje de commit [Enter = 'Actualizacion automatica']: "
  if "!COMMIT_MSG!"=="" set "COMMIT_MSG=Actualizacion automatica"
  git add -A
  git commit -m "!COMMIT_MSG!"
  git push origin main
  if errorlevel 1 (
    echo [ERROR] Fallo git push.
    exit /b 1
  )
  echo   [OK] Push completado.

  echo.
  echo [4/5] Desplegando modal_worker.py en Modal...
  pushd vision-worker
  "%PYTHON_BIN%" -m modal deploy modal_worker.py
  if errorlevel 1 (
    echo   [WARN] Modal fallo. Si no tienes sesion ejecuta: venv\Scripts\python.exe -m modal token new
  ) else (
    echo   [OK] Modal actualizado.
  )
  popd
)

echo.
echo [5/5] Verificando estado en vivo...
curl -sS -m 12 -o nul -w "  Vercel HUD   : HTTP %%{http_code}\n" https://tkd-stream-poc.vercel.app
curl -sS -m 12 -o nul -w "  Render Broker: HTTP %%{http_code}\n" https://tkd-event-broker.onrender.com/api/eventos/health
curl -sS -m 12 -o nul -w "  Modal Storage: HTTP %%{http_code}\n" https://bastiantobar--tkd-vision-worker-video-api.us-east.modal.run/health

echo.
echo ======================================================================
echo   Listo. HUD: https://tkd-stream-poc.vercel.app
echo ======================================================================
pause

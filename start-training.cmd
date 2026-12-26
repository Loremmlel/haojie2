@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=%~dp0training\.venv\Scripts\python.exe"
set "DLL=%~dp0artifacts\native-target\release\haojie_native.dll"
set "PORT=8765"

if not exist "%PY%" (
  echo 未找到虚拟环境 Python：%PY%
  echo 请先按 training\README.md 安装训练依赖。
  pause
  exit /b 1
)

if not exist "%DLL%" (
  echo 未找到原生规则库：%DLL%
  echo 请先运行：cargo build --locked --release --lib --manifest-path native/engine/Cargo.toml --target-dir artifacts/native-target
  pause
  exit /b 1
)

echo 正在启动浩劫训练台（按 Ctrl+C 关闭）...
"%PY%" -B -m training.haojie web --port %PORT% --open
if errorlevel 1 pause

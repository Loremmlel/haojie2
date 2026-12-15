@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=%~dp0training\.venv\Scripts\python.exe"
set "DLL=%~dp0artifacts\native-target\release\haojie_native.dll"
set "PORT=8765"
set "URL=http://127.0.0.1:%PORT%"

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

"%PY%" -B -c "import socket, sys; s = socket.socket(); rc = s.connect_ex(('127.0.0.1', %PORT%)); s.close(); sys.exit(0 if rc == 0 else 1)"
if %errorlevel%==0 (
  echo 训练台已在运行，正在打开页面：%URL%
  start "" "%URL%"
  exit /b 0
)

start "" /b pwsh.exe -NoProfile -Command "for ($i = 0; $i -lt 50; $i++) { try { $c = [Net.Sockets.TcpClient]::new('127.0.0.1', %PORT%); $c.Close(); Start-Process '%URL%'; break } catch { Start-Sleep -Milliseconds 200 } }"
echo 正在启动浩劫训练台（按 Ctrl+C 关闭）...
"%PY%" -B -m training.haojie web --port %PORT%
if errorlevel 1 pause

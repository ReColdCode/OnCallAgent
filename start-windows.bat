@echo off
setlocal EnableExtensions EnableDelayedExpansion

echo ====================================
echo Starting SuperBizAgent
echo ====================================
echo.

echo [1/8] Checking package manager...
where uv >nul 2>&1
if errorlevel 1 (
    echo [INFO] uv not found; falling back to pip
    echo [TIP] Install uv to speed up installs: pip install uv
    set USE_UV=0
) else (
    echo [OK] uv detected
    set USE_UV=1
)
echo.

echo [2/8] Configuring Python version...
if exist .python-version (
    set /p PYTHON_VERSION=<.python-version
    echo [INFO] Current version: !PYTHON_VERSION!
    
    echo !PYTHON_VERSION! | findstr /C:"3.10" >nul
    if not errorlevel 1 (
        echo [WARN] Python 3.10 is not supported; updating to 3.13...
        echo 3.13> .python-version
        echo [OK] Updated to Python 3.13
    )
) else (
    echo [INFO] Creating .python-version...
    echo 3.13> .python-version
)
echo.

echo [3/8] Creating/syncing virtualenv...
if exist .venv\Scripts\python.exe (
    echo [INFO] Virtualenv exists; syncing...
    
    if "%USE_UV%"=="1" (
        uv sync 2>nul
        if errorlevel 1 (
            echo [WARN] uv sync failed; using pip...
            .venv\Scripts\python.exe -m pip install -e . -q
        ) else (
            echo [OK] Synced with uv
        )
    ) else (
        echo [INFO] Installing with pip...
        .venv\Scripts\python.exe -m pip install -e . -q
    )
) else (
    echo [INFO] Creating new virtualenv...
    
    if "%USE_UV%"=="1" (
        echo [INFO] Trying uv sync...
        uv sync 2>nul
        if not errorlevel 1 (
            echo [OK] Created with uv
            goto :venv_created
        )
        echo [WARN] uv sync failed; falling back...
    )
    
    echo [INFO] Creating with python -m venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtualenv
        echo [TIP] Ensure Python 3.11+ is installed and on PATH
        pause
        exit /b 1
    )
    
    echo [INFO] Installing dependencies; this may take a few minutes...
    .venv\Scripts\python.exe -m pip install --upgrade pip -q
    .venv\Scripts\python.exe -m pip install -e . -q
    if errorlevel 1 (
        echo [ERROR] Dependency install failed
        pause
        exit /b 1
    )
    echo [OK] Virtualenv created
)

:venv_created
echo [OK] Virtualenv ready
echo.

set PYTHON_CMD=.venv\Scripts\python.exe

echo [4/8] Starting Milvus via Docker...
where docker >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker CLI not found in PATH
    echo [TIP] Install Docker Desktop and restart the terminal, then rerun start-windows.bat
    pause
    exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is installed but not running
    echo [TIP] Start Docker Desktop, wait until it is ready, then rerun start-windows.bat
    pause
    exit /b 1
)
docker ps --format "{{.Names}}" | findstr "milvus-standalone" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Milvus container is already running
) else (
    docker compose -f vector-database.yml up -d
    if errorlevel 1 (
        echo [ERROR] Docker start failed; ensure Docker Desktop is running
        pause
        exit /b 1
    )
    echo [INFO] Waiting for Milvus: 10s...
    timeout /t 10 /nobreak >nul
)
echo [OK] Milvus ready
echo.

echo [5/8] Starting CLS MCP server...
start "CLS MCP Server" /min %PYTHON_CMD% mcp_servers/cls_server.py
timeout /t 2 /nobreak >nul
echo [OK] CLS MCP started
echo.

echo [6/8] Starting Monitor MCP server...
start "Monitor MCP Server" /min %PYTHON_CMD% mcp_servers/monitor_server.py
timeout /t 2 /nobreak >nul
echo [OK] Monitor MCP started
echo.

echo [7/8] Starting FastAPI...
start "SuperBizAgent API" %PYTHON_CMD% -m uvicorn app.main:app --host 0.0.0.0 --port 9900
echo [INFO] Waiting for API: 15s...
timeout /t 15 /nobreak >nul
echo.

echo.
echo [INFO] Checking API health...
curl -s http://localhost:9900/health >nul 2>&1
if errorlevel 1 (
    echo [WARN] API may not be ready yet; please wait a bit and retry
) else (
    echo [OK] FastAPI is healthy
    echo.
    
    echo [8/8] Uploading docs to vector DB...
    for %%f in (aiops-docs\*.md) do (
        echo   Uploading: %%~nxf
        curl -s -X POST http://localhost:9900/api/upload -F "file=@%%f" >nul 2>&1
    )
    echo [OK] Docs uploaded
)

echo.
echo ====================================
echo All services started
echo ====================================
echo Web: http://localhost:9900
echo API docs: http://localhost:9900/docs
echo.
echo Logs:
echo   - FastAPI: logs\app_*.log
echo   - CLS MCP: type mcp_cls.log
echo   - Monitor: type mcp_monitor.log
echo Stop: stop-windows.bat
echo ====================================
pause

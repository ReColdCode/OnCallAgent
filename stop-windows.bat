@echo off
setlocal EnableExtensions
echo ====================================
echo Stopping SuperBizAgent
echo ====================================
echo.

echo [1/4] Stopping FastAPI...
taskkill /FI "WINDOWTITLE eq SuperBizAgent API*" /F >nul 2>&1
if errorlevel 1 (
    echo [INFO] FastAPI is not running or already stopped
) else (
    echo [OK] FastAPI stopped
)
echo.

echo [2/4] Stopping CLS MCP...
taskkill /FI "WINDOWTITLE eq CLS MCP Server*" /F >nul 2>&1
if errorlevel 1 (
    echo [INFO] CLS MCP is not running or already stopped
) else (
    echo [OK] CLS MCP stopped
)
echo.

echo [3/4] Stopping Monitor MCP...
taskkill /FI "WINDOWTITLE eq Monitor MCP Server*" /F >nul 2>&1
if errorlevel 1 (
    echo [INFO] Monitor MCP is not running or already stopped
) else (
    echo [OK] Monitor MCP stopped
)
echo.

echo [4/4] Stopping Milvus via Docker...
where docker >nul 2>&1
if errorlevel 1 (
    echo [INFO] Docker CLI not found; skipping Milvus stop
    goto :done
)
docker ps --format "{{.Names}}" | findstr "milvus" >nul 2>&1
if not errorlevel 1 (
    docker compose -f vector-database.yml down
    if errorlevel 1 (
        echo [ERROR] Failed to stop Docker containers
    ) else (
        echo [OK] Milvus stopped
    )
) else (
    echo [INFO] Milvus is not running
)
echo.

:done
echo ====================================
echo All services stopped
echo ====================================
echo.
echo Tip:
echo   - To remove Docker volumes too:
echo     docker compose -f vector-database.yml down -v
echo.
pause

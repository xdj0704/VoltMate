@echo off
REM VoltMate 启动脚本 (Windows)
echo 正在初始化数据库...
python data/init_db.py
echo.
echo 正在启动服务...
echo 浏览器打开 http://localhost:8000
echo 按 Ctrl+C 停止
uvicorn app.main:app --host 0.0.0.0 --port 8000

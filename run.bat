@echo off
REM ============================================================
REM  jp-zh-subtitle  -  run pipeline
REM  Example:
REM      run.bat "D:\videos\movie.mp4"
REM      run.bat "D:\videos" --asr-only
REM ============================================================
setlocal
call "%~dp0env.bat"
"%PROJECT_ROOT%\env\python.exe" "%PROJECT_ROOT%\src\run.py" %*
endlocal

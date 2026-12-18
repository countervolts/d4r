@echo off
rem Runs uninstall.ps1 (removes d4r from this game; asks partial or full) without changing PowerShell's execution
rem policy. Options are passed on, e.g. uninstall.cmd -Full. One line: uninstall.ps1 deletes this file, and cmd reads
rem a batch file line by line.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %* || pause & exit /b

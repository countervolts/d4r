@echo off
rem Runs uninstall.ps1 (removes d4r from this game; asks partial or full) without changing PowerShell's execution
rem policy. Options are passed on, e.g. uninstall.cmd -Full. One line: uninstall.ps1 deletes this file, and cmd reads
rem a batch file line by line. (goto) ends the batch file without reading it again, which would be an error by then.
rem In the installed plugin's d4r\ folder it leaves that folder first, to let it be deleted.
(if exist "%~dp0optiscaler_plugin.ps1" cd /d "%~dp0..") & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninstall.ps1" %* && ((goto) 2>nul & cd .) || (pause & exit /b 1)

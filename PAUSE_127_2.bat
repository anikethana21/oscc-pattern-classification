@echo off
setlocal
echo PAUSE requested at %DATE% %TIME% > D:\Project\PAUSE_127_2.txt
echo.
echo [PAUSE SCHEDULED] Created D:\Project\PAUSE_127_2.txt
echo Model 127.2 will finish the current epoch, save weights\last_checkpoint.pt,
echo and exit cleanly with code 42.
echo Run D:\Project\LAUNCH_OVERNIGHT_127_2.bat later to resume from that exact epoch.
pause

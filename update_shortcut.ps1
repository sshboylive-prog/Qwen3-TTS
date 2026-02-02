$WScriptShell = New-Object -ComObject WScript.Shell
$Shortcut = $WScriptShell.CreateShortcut([System.Environment]::GetFolderPath('Desktop') + '\Qwen3-TTS.lnk')
$Shortcut.TargetPath = 'd:\AI2\Qwen3-TTS-WebUI\start_tts_simple.bat'
$Shortcut.WorkingDirectory = 'd:\AI2\Qwen3-TTS-WebUI'
$Shortcut.Save()
Write-Host 'Shortcut updated to use new batch file!' -ForegroundColor Green
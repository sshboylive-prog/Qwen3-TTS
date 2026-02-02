$WScriptShell = New-Object -ComObject WScript.Shell
$Shortcut = $WScriptShell.CreateShortcut([System.Environment]::GetFolderPath('Desktop') + '\Qwen3-TTS.lnk')
$Shortcut.TargetPath = 'd:\AI2\Qwen3-TTS-WebUI\启动Qwen3-TTS.bat'
$Shortcut.WorkingDirectory = 'd:\AI2\Qwen3-TTS-WebUI'
$Shortcut.Save()
Write-Host 'Shortcut created on desktop!' -ForegroundColor Green
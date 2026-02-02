$WScriptShell = New-Object -ComObject WScript.Shell
$Shortcut = $WScriptShell.CreateShortcut([System.Environment]::GetFolderPath('Desktop') + '\Qwen3-TTS.lnk')
$Shortcut.TargetPath = 'd:\AI2\Qwen3-TTS-WebUI\启动Qwen3-TTS.bat'
$Shortcut.WorkingDirectory = 'd:\AI2\Qwen3-TTS-WebUI'
$Shortcut.Save()
Write-Host '快捷方式已创建到桌面！' -ForegroundColor Green
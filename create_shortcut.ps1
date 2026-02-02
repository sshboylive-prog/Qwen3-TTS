$shell = New-Object -ComObject WScript.Shell
$desktopPath = [Environment]::GetFolderPath('Desktop')
$shortcutPath = Join-Path -Path $desktopPath -ChildPath 'Qwen3-TTS.lnk'
$targetPath = 'D:\AI2\Qwen3-TTS-WebUI\start_qwen_tts.bat'
$workingDirectory = 'D:\AI2\Qwen3-TTS-WebUI'
$iconLocation = 'C:\Windows\System32\SHELL32.dll, 153'

$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $targetPath
$shortcut.WorkingDirectory = $workingDirectory
$shortcut.IconLocation = $iconLocation
$shortcut.Save()

Write-Host "快捷方式已创建到桌面: $shortcutPath"
$shell = New-Object -ComObject WScript.Shell
$desktopPath = [Environment]::GetFolderPath('Desktop')
$shortcutPath = Join-Path -Path $desktopPath -ChildPath 'Qwen3-TTS.lnk'
$targetPath = 'powershell.exe'
$arguments = '-ExecutionPolicy Bypass -File "D:\AI2\Qwen3-TTS-WebUI\run_tts.ps1"'
$workingDirectory = 'D:\AI2\Qwen3-TTS-WebUI'
$iconLocation = 'C:\Windows\System32\SHELL32.dll, 153'

$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $targetPath
$shortcut.Arguments = $arguments
$shortcut.WorkingDirectory = $workingDirectory
$shortcut.IconLocation = $iconLocation
$shortcut.Save()

Write-Host "快捷方式已创建到桌面: $shortcutPath"
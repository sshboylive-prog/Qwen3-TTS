Set WshShell = CreateObject("WScript.Shell")
Set shortcut = WshShell.CreateShortcut(WshShell.SpecialFolders("Desktop") & "\Qwen3-TTS.lnk")
shortcut.TargetPath = "d:\AI2\Qwen3-TTS-WebUI\启动Qwen3-TTS.bat"
shortcut.WorkingDirectory = "d:\AI2\Qwen3-TTS-WebUI"
shortcut.Save
MsgBox "快捷方式已创建到桌面！", vbInformation, "提示"
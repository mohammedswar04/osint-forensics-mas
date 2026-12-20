# Puts a shortcut to the control panel on this user's desktop. Run it once per computer.
$panel = Join-Path $PSScriptRoot "control_panel.ps1"
$path = Join-Path ([Environment]::GetFolderPath("Desktop")) "لوحة تحكم الموقع.lnk"
$link = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$link.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$link.Arguments = "-NoProfile -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$panel`""
$link.WorkingDirectory = Split-Path $PSScriptRoot -Parent
$link.IconLocation = Join-Path $PSScriptRoot "icon.ico"
$link.WindowStyle = 7
$link.Save()
Write-Host "Created: $path"

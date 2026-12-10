# 启动「大肥鱼」本地聊天页面：起一个只监听 127.0.0.1 的服务，再用默认浏览器打开。
# 用法：右键「使用 PowerShell 运行」，或 powershell -File 启动聊天.ps1
$ErrorActionPreference = 'Stop'
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path

# 先确认 Ollama 在跑
try {
    $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 5
} catch {
    Write-Host 'Ollama 没在运行。先启动 Ollama（开始菜单或托盘图标），再跑这个脚本。' -ForegroundColor Yellow
    exit 1
}

Start-Process -FilePath 'python' -ArgumentList @((Join-Path $dir 'serve_chat.py')) -WorkingDirectory $dir -WindowStyle Hidden
Start-Sleep -Milliseconds 1200
$url = 'http://127.0.0.1:8770/'
Write-Host "聊天页面：$url"
Write-Host '关掉服务：在任务管理器结束对应的 python.exe，或关掉它的命令行窗口。'
Start-Process $url

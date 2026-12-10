# 自检：聊天页面 + 本地模型
# 用法：powershell -File verify-chat.ps1
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$fail = 0

Write-Host '=== 1. Ollama ===' -ForegroundColor Cyan
try {
    $tags = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 8
    $names = ($tags.models | ForEach-Object { $_.name })
    Write-Host ($names -join ', ')
    if (-not ($names -match '^qwen3-dafeiyu')) {
        $modelDir = Join-Path (Split-Path -Parent $here) 'model'
    Write-Host ("缺少 qwen3-dafeiyu。生成：ollama create qwen3-dafeiyu -f " + (Join-Path $modelDir 'Modelfile.dafeiyu')) -ForegroundColor Yellow
        $fail++
    }
} catch {
    Write-Host ('连不上 Ollama：' + $_.Exception.Message) -ForegroundColor Red
    $fail++
}

Write-Host '=== 2. 聊天页面服务 ===' -ForegroundColor Cyan
try {
    $page = Invoke-WebRequest -Uri 'http://127.0.0.1:8770/' -TimeoutSec 8 -UseBasicParsing
    Write-Host ("页面 HTTP " + $page.StatusCode + "，" + $page.RawContentLength + " 字节")
} catch {
    Write-Host ("页面没起。运行：" + (Join-Path $here 'launch.ps1')) -ForegroundColor Yellow
    $fail++
}

Write-Host '=== 3. 跨域（浏览器是 8770，Ollama 是 11434）===' -ForegroundColor Cyan
$head = curl.exe -s -D - -o NUL -H 'Origin: http://127.0.0.1:8770' http://127.0.0.1:11434/api/tags
$acao = ($head | Select-String -Pattern 'access-control-allow-origin').ToString()
if ($acao -match '8770') { Write-Host "OK $acao" } else { Write-Host 'Ollama 没放行 8770 来源，聊天页会报 CORS' -ForegroundColor Yellow; $fail++ }

Write-Host '=== 4. 一次真实对话 ===' -ForegroundColor Cyan
try {
    $payload = @{
        model    = 'qwen3-dafeiyu'
        stream   = $false
        messages = @(@{ role = 'user'; content = '你是谁啊' })
        options  = @{ num_ctx = 8192 }
    } | ConvertTo-Json -Depth 6
    $reply = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/chat' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($payload)) -TimeoutSec 120
    Write-Host ('回答：' + $reply.message.content)
} catch {
    Write-Host ('调用失败：' + $_.Exception.Message) -ForegroundColor Red
    $fail++
}

if ($fail -eq 0) { Write-Host '自检通过，打开 http://127.0.0.1:8770/ 即可聊天。' -ForegroundColor Green }
else { Write-Host ("有 " + $fail + " 项不通过，见上。") -ForegroundColor Yellow }

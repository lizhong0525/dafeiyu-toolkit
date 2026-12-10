# 从会话记录重建「大肥鱼」聊天模型（数据不够时会明确告诉你别训）
# 用法：powershell -File run-distill.ps1 [-Converter <llama.cpp 的 convert_hf_to_gguf.py>]
param(
    [string]$Root = (Split-Path -Parent $MyInvocation.MyCommand.Path),
    [string]$Converter = ''
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$root = $Root
$modelDir = Join-Path (Split-Path -Parent $root) 'model'
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "缺少训练环境：$py（先 pip install peft accelerate datasets bitsandbytes gguf sentencepiece）" }

$base = Join-Path $root 'base\Qwen3-4B-Instruct-2507'
if (-not (Test-Path (Join-Path $base 'model-00003-of-00003.safetensors'))) {
    throw "基座权重不完整：$base"
}

Write-Host '=== 1/6 抽取语料 ===' -ForegroundColor Cyan
& python (Join-Path $root 'extract_sessions.py')

Write-Host '=== 2/6 过滤出闲聊数据 ===' -ForegroundColor Cyan
& python (Join-Path $root 'build_chat_data.py')

$stats = Get-Content (Join-Path $root 'data\chat-train.jsonl') -ErrorAction SilentlyContinue
$count = if ($stats) { $stats.Count } else { 0 }
if ($count -lt 200) {
    Write-Host "闲聊样本只有 $count 条（<200）。这个量训出来只会复读，建议继续用提示词版人格：" -ForegroundColor Yellow
    Write-Host ("  ollama create qwen3-dafeiyu -f " + (Join-Path $modelDir 'Modelfile.dafeiyu'))
    exit 0
}

Write-Host '=== 3/6 QLoRA 训练（带人格 system）===' -ForegroundColor Cyan
& $py (Join-Path $root 'train_qlora.py') --base $base --train (Join-Path $root 'data\chat-train.jsonl') --val (Join-Path $root 'data\chat-val.jsonl') --out (Join-Path $root 'out\lora-chat') --epochs 1 --lr 3e-5 --max-len 1024

Write-Host '=== 4/6 合并 LoRA ===' -ForegroundColor Cyan
& $py (Join-Path $root 'merge_lora.py') --base $base --adapter (Join-Path $root 'out\lora-chat') --out (Join-Path $root 'out\merged-chat')

Write-Host '=== 5/6 转 GGUF（Ollama 自带量化要 MLX，Windows 不可用）===' -ForegroundColor Cyan
$env:NO_LOCAL_GGUF = '1'
if (-not $Converter) { throw '需要 llama.cpp 的 convert_hf_to_gguf.py：-Converter <路径>' }
& $py $Converter (Join-Path $root 'out\merged-chat') --outfile (Join-Path $root 'out\qwen3-dafeiyu-chat-q8_0.gguf') --outtype q8_0

Write-Host '=== 6/6 导入 Ollama 并对照评估 ===' -ForegroundColor Cyan
$env:DAFEIYU_BASE = (Join-Path $root 'out\qwen3-dafeiyu-chat-q8_0.gguf')
$env:DAFEIYU_OUT = (Join-Path $modelDir 'Modelfile.chat-tuned')
& python (Join-Path (Split-Path -Parent $root) 'model\build_modelfile.py')
& ollama create qwen3-dafeiyu-chat -f (Join-Path $modelDir 'Modelfile.chat-tuned')
& python (Join-Path $root 'eval_models.py') 'qwen3:4b-instruct-2507-q4_K_M' 'qwen3-dafeiyu' 'qwen3-dafeiyu-chat'

Write-Host ('完成。评估见 ' + (Join-Path $root 'eval.md')) -ForegroundColor Green

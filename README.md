# 大肥鱼 · 本地聊天与技能体检工具包

三个跑在本机的小工具，用来做一件事：**让一个本地小模型用「大肥鱼」的口吻陪人聊天**，顺带给 DeepSeek Harness（DSH）的技能库做体检。

- **聊天页**：单文件 HTML + 本地静态服务，直连 Ollama，流式输出、多会话、人格可配。
- **技能体检台**：扫描 DSH 技能目录，按「能不能被发现 / 会不会跑挂 / 有没有密钥」逐条判定，页面可筛选、可一键重新体检。
- **人格与蒸馏脚本**：把人格写进 Modelfile 或 system prompt；也包含把会话日志转成训练数据、QLoRA 微调、导出 GGUF 的完整脚本（附「什么情况下不该训」的实测结论）。

默认人格是「大肥鱼」——一只住在你电脑里的鲸鱼娘。你可以换成任何人。

## 环境

- Windows（脚本按 PowerShell 写，Python 3.11+）
- 本地推理用 [Ollama](https://ollama.com)
- 聊天页只需要浏览器 + Ollama；体检台只需要 Python；微调需要 NVIDIA 显卡（8GB 显存可跑 4B 的 4-bit QLoRA）

## 一、聊天页（最先跑起来的那个）

```powershell
# 1. 准备模型：非思考版的 Qwen3-4B，约 2.5GB
ollama pull qwen3:4b-instruct-2507-q4_K_M

# 2. 生成人格 Modelfile 并建模型
python model/build_modelfile.py --base qwen3:4b-instruct-2507-q4_K_M --out Modelfile.dafeiyu
ollama create qwen3-dafeiyu -f Modelfile.dafeiyu

# 3. 起页面（只监听 127.0.0.1）
python chat/serve_chat.py
# 打开 http://127.0.0.1:8770/
```

也可以直接运行 `chat/launch.ps1`（会先检查 Ollama 是否在跑，再开浏览器）。

页面能力：流式输出与「停止」、多会话（存浏览器 localStorage）、人格三预设（聊天 / 简洁 / 无）、温度与上下文长度、自动列出本地模型、复制消息、导出 Markdown。

**为什么必须经 http 打开**：浏览器从 `file://` 发出的请求 Origin 是 `null`，Ollama 会拒绝；从 `127.0.0.1` 才放行。

## 二、技能体检台

```powershell
git clone https://github.com/nmb1337/dafeiyu-skills.git
python skills/install-skills.py --repo dafeiyu-skills --target "$HOME/.dsh/skills"
python skills/audit_skills.py --root "$HOME/.dsh/skills" --out-json skills-audit.json
python skills/build_checker.py --audit skills-audit.json --out skills-checker.html
python skills/serve_checker.py            # http://127.0.0.1:8765/skills-checker.html
```

判定分三级：

| 级别 | 含义 | 例子 |
|---|---|---|
| `fail` | DSH 根本发现不了，或整条被忽略 | 没有 `SKILL.md`、frontmatter 缺 `name`、名字不是 kebab-case、正文里有真密钥 |
| `warn` | 能加载，但直接执行大概率失败 | 引用了没打包的 `scripts/*.py`、写着别人的机器路径、把 `$HERMES_HOME` 当凭证目录 |
| `info` | 只是来源说明里提到别的运行时 | 不影响使用 |

页面上的「重新体检」会调用 `/api/audit` 重新扫描并原地刷新，不用回命令行。`skills/uninstall-skills.py` 只删安装清单里记录的那些目录，不动你原有的技能。

> 技能本体不随本仓库分发。[nmb1337/dafeiyu-skills](https://github.com/nmb1337/dafeiyu-skills) 是 MIT 许可，请从上游获取。

## 三、人格与蒸馏

人格由两部分组成：

- `model/persona-system.txt`：system 提示词（短句、先接话、不奉承、不知道就说不知道、情绪先接住）
- `model/chat-fewshots.json`：手写的 few-shot 对话（打招呼、吐槽、被夸、边界、晚安）

两者都被 `build_modelfile.py` 写进 Modelfile 的 `SYSTEM` / `MESSAGE`，所以 `ollama create` 出来的模型自带人格；也可以只在页面设置里贴 system prompt，不改模型。

### 微调脚本（以及一句实话）

`distill/` 里有完整的链路：抽会话 → 筛闲聊 → QLoRA → 合并 → 转 GGUF → 导入 Ollama → 固定探针对照。

```powershell
python distill/extract_sessions.py --sessions "$HOME/.dsh/sessions" --out distill-out
python distill/build_chat_data.py --src distill-out/data/sft.jsonl --out-dir distill-out/data
python distill/train_qlora.py --base Qwen/Qwen3-4B-Instruct-2507 --train distill-out/data/chat-train.jsonl --out distill-out/lora
```

但先说清楚：**这份仓库作者实测过，用小样本会话日志微调 4B 去学人格，效果比不过一句好用的 system prompt**。当时 757 条会话里筛出的「像聊天」样本只有 34 条，训完的模型会复读工作流水、还会编造磁盘数字。`run-distill.ps1` 会在闲聊样本少于 200 条时直接劝退。

真要走微调，至少准备上千条真正的闲聊对话，并且训练时把人格 system 一起喂进去（`train_qlora.py --system-file` 支持）。

### 导出模型的两个坑（Windows + 新版 Ollama）

- `ollama create --quantize q4_K_M` 报「只支持 int4/int8/…」；改用 `int4` 又报 `MLX runtime is not available`（Windows 没有 MLX）。
- `ADAPTER <lora>` 报「LoRA adapters are no longer supported」。

可行路径：llama.cpp 的 `convert_hf_to_gguf.py --outtype q8_0` 转出 GGUF，再 `ollama create -f Modelfile`（`FROM <xxx.gguf>`），无需 `--quantize`。

## 目录

```
chat/      聊天页（index.html 单文件）、本地服务、渲染测试
skills/    安装/体检/单文件体检台/本地服务
model/     人格提示词、few-shot、Modelfile 生成器
distill/   会话抽取、闲聊筛选、QLoRA、合并、GGUF、对照评估
verify-chat.ps1  聊天页 + 模型自检
```

依赖：Python 标准库（体检台）；`pyyaml`（技能解析）；`transformers`/`peft`/`accelerate`/`datasets`/`bitsandbytes`/`gguf`/`sentencepiece`（仅微调）。

## 注意

- 本仓库**不含**任何会话记录、技能本体、模型权重；`distill/data`、`out`、`*.gguf`、`*.safetensors` 都在 `.gitignore` 里。
- 体检台与聊天页都只监听 `127.0.0.1`，不对外网开放。
- Windows PowerShell 5.1 读 `.ps1` 要 UTF-8 **带 BOM**，否则中文注释会把语法弄坏——本仓库的脚本已经带 BOM。

## License

MIT。人格文案与 few-shot 为作者手写，随仓库一同 MIT。

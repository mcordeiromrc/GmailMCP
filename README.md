# ChatGmailMCP Local Agent (LangGraph + LocalMCPServer + OpenRouter)

Projeto de portfólio que cria um **servidor MCP local** para o Gmail (usando a **Gmail API oficial**) e um **agente/cliente** que conversa via chat e chama ferramentas MCP para listar, ler, resumir, enviar e modificar emails.

## O que este projeto faz

- Expõe ferramentas MCP locais para o Gmail via `gmail_mcp_server.py` (MCP sobre STDIO)
- Usa um agente em `gmail_agent_client.py` (LangGraph + OpenRouter) para:
  - interpretar pedidos em linguagem natural
  - executar ferramentas MCP (listar/ler/contar/enviar/arquivar/lixeira)
  - responder em português brasileiro

## Arquitetura (visão rápida)

- **Gmail API (Google)**: é o “motor” que acessa de fato a sua conta Gmail.
- **Servidor MCP local**: encapsula operações da Gmail API em ferramentas MCP.
- **Agente (LangGraph)**: orquestra as etapas e decide quando chamar ferramentas.
- **LLM (OpenRouter)**: faz o raciocínio e tool-calling.

## Requisitos

- Python 3.11+ (recomendado)
- Conta Google com Gmail
- Um projeto no Google Cloud com OAuth Client (Desktop) e Gmail API habilitada
- Uma API key da OpenRouter

## Instalação

1) Crie e ative um virtualenv:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Instale dependências:

```powershell
pip install -r requirements.txt
```

## Configuração (segurança)

Este projeto manipula emails reais. Nunca versiona credenciais.

- Não commite:
  - `.env`
  - `token.json`
  - `credentials.json`

O `.gitignore` já está configurado para isso.

### 1) Google OAuth (credentials.json)

Baixe o `credentials.json` no Google Cloud Console (OAuth Client ID) e coloque na raiz do projeto.

### 2) Gerar token.json (OAuth)

Execute:

```powershell
python .\oauth_gmail.py
```

Isso abre o navegador para você autorizar e cria `token.json`.

### 3) Variáveis do OpenRouter (.env)

Crie um `.env` na raiz com:

```env
OPENROUTER_API_KEY=coloque_sua_chave_aqui
OPENAI_API_BASE=https://openrouter.ai/api/v1
OPENAI_MODEL=openai/gpt-oss-20b:free
```

## Como rodar

### Rodar o agente (recomendado)

```powershell
python .\gmail_agent_client.py
```

O agente inicia o servidor MCP local automaticamente como subprocesso.

## Exemplos de prompts

- “Quantos emails eu recebi esta semana?”
- “Liste 5 emails na Lixeira do remetente BOX.Petiko.”
- “Me mostre o conteúdo do email mais recente de hoje.”
- “Envie um email para a@x.com, b@y.com com assunto ‘Teste’ e corpo ‘Olá’.”
- “Arquive esses emails.” (o agente deve pedir confirmação antes de modificar)

## Ferramentas MCP (principais)

As ferramentas são expostas em `gmail_mcp_server.py`. Exemplos:

- `list_messages(query, max_results)`
- `get_email_content(message_id)`
- `modify_messages(message_ids, action)`
  - `trash`, `archive`, `remove_label:<LABEL_ID>`
- `send_message(to, subject, body)`

## Observações importantes

- “Excluir” aqui normalmente significa mover para a **Lixeira** (`trash`). Exclusão permanente é diferente.
- Tool calling em modelos “free” pode variar; se um modelo “encenar” tool calls em texto, troque o modelo.

## Estrutura do projeto

- `oauth_gmail.py`: gera/atualiza `token.json`
- `gmail_mcp_server.py`: servidor MCP local (Gmail API → tools MCP)
- `gmail_agent_client.py`: agente/cliente (LangGraph + OpenRouter) que usa tools MCP
- `requirements.txt`: dependências Python


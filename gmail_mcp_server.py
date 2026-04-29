"""
gmail_mcp_server.py

O que este arquivo faz (visao geral):
- Implementa um servidor MCP local (via FastMCP).
- Esse servidor expõe "tools" (ferramentas) para o seu agente/LLM usar:
  - contar emails por query
  - buscar emails por query (retorna IDs)
  - ler um email por ID (headers + snippet; opcionalmente corpo)

Por que isso existe:
- O Gmail MCP remoto do Google (gmailmcp.googleapis.com) pode bloquear por permissao.
- Rodando localmente, voce controla a autenticacao (token.json) e consegue acessar seu Gmail via Gmail API.
- Depois, um agente (LangGraph/OpenRouter/etc.) so precisa "chamar tools" MCP para operar no seu email.

Como rodar:
- Primeiro garanta que token.json existe (rodando oauth_gmail.py).
- Depois:
  python gmail_mcp_server.py

Importante:
- Este servidor usa STDIO (stdin/stdout) como transporte MCP.
- Ele fica "rodando" esperando um cliente MCP conectar (por exemplo, um chat/agent).
"""

import base64  # Usado para decodificar o corpo do email (base64url do Gmail).
import asyncio  # Para executar chamadas bloqueantes da Gmail API em thread (tools async).
import os  # Caminhos e verificacao de arquivos.
from email.message import EmailMessage  # Para construir emails MIME no envio.
from typing import Any  # Tipagem generica para dicts e dados vindos da API.

# FastMCP: forma ergonomica de criar servidor MCP e registrar tools com @mcp.tool()
from mcp.server import FastMCP

# Credenciais OAuth carregadas do token.json
from google.oauth2.credentials import Credentials

# Cliente oficial para chamar a Gmail API (REST) a partir do Python
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# =========================
# 1) Configuracao basica
# =========================

# Base do projeto: a pasta onde este arquivo esta.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Arquivo do token OAuth (gerado pelo oauth_gmail.py).
TOKEN_FILE = os.path.join(BASE_DIR, "token.json")

# Escopo usado para criar o token.
# Aqui estamos assumindo que seu token.json foi criado com este escopo.
SCOPES = ["https://mail.google.com/"]


# ==========================================================
# 2) Funcoes auxiliares (nao sao tools, sao "infra" do server)
# ==========================================================

def load_gmail_credentials() -> Credentials:
    """
    Carrega credenciais OAuth do arquivo token.json.

    Por que existe:
    - A Gmail API precisa de credenciais (access token / refresh token).
    - O google-api-python-client usa esse objeto Credentials para assinar requests.

    O que retorna:
    - Um objeto Credentials pronto para ser usado em build("gmail", "v1", ...).
    """
    if not os.path.exists(TOKEN_FILE):
        # Erro bem claro para voce saber o que fazer.
        raise FileNotFoundError(
            f"token.json nao encontrado em: {TOKEN_FILE}. Rode primeiro: python oauth_gmail.py"
        )

    # Lemos o token.json e validamos que ele contem os escopos esperados.
    # (Se escopos nao baterem, a API pode negar certas operacoes.)
    creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    return creds


def gmail_service():
    """
    Cria um "service" para chamar a Gmail API.

    Por que existe:
    - A API do Gmail tem varias rotas: users().messages().list/get/send/trash etc.
    - O build(...) cria um cliente Python para essas rotas.

    Observacao:
    - cache_discovery=False evita criar arquivos de cache e reduz warnings.
    """
    creds = load_gmail_credentials()
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def parse_headers(payload_headers: list[dict[str, Any]] | None) -> dict[str, str]:
    """
    Converte a lista de headers do Gmail (list[{"name":..., "value":...}]) para dict.

    Por que existe:
    - Facilita acessar Subject/From/Date sem varrer lista toda no cliente.
    """
    result: dict[str, str] = {}
    if not payload_headers:
        return result

    for h in payload_headers:
        name = h.get("name")
        value = h.get("value")
        if isinstance(name, str) and isinstance(value, str):
            result[name.lower()] = value
    return result


def b64url_to_text(data: str) -> str:
    """
    Decodifica base64url (formato usado pelo Gmail API) para texto.

    Gmail API:
    - payload.body.data vem em base64url, nao base64 padrao.
    """
    # Ajusta padding para ser multiplo de 4
    padded = data + "=" * (-len(data) % 4)
    raw = base64.urlsafe_b64decode(padded.encode("utf-8"))
    return raw.decode("utf-8", errors="replace")


def extract_text_from_payload(payload: dict[str, Any]) -> str:
    """
    Extrai texto de um payload MIME do Gmail.

    Por que isso e necessario:
    - Um email pode ser multipart/alternative, multipart/mixed etc.
    - O texto pode estar em text/plain ou text/html em partes diferentes.
    - Aqui pegamos o que aparecer de text/plain e text/html.

    Observacao:
    - Esta extracao e simples (boa para aprender).
    - Para producao, voce pode preferir priorizar text/plain ou usar um parser MIME melhor.
    """
    texts: list[str] = []

    def walk(part: dict[str, Any]) -> None:
        mime_type = part.get("mimeType")
        body = part.get("body") or {}
        data = body.get("data")

        # Se for texto e tiver data, decodifica e acumula
        if mime_type in ("text/plain", "text/html") and isinstance(data, str) and data:
            texts.append(b64url_to_text(data))
            return

        # Se tiver sub-partes, desce na arvore
        parts = part.get("parts")
        if isinstance(parts, list):
            for p in parts:
                if isinstance(p, dict):
                    walk(p)

    walk(payload)

    # Junta tudo em uma string final (remove vazios).
    return "\n".join(t.strip() for t in texts if isinstance(t, str) and t.strip())

def extract_plain_text_from_payload(payload: dict[str, Any]) -> str:
    """
    Extrai apenas partes text/plain do payload MIME do Gmail.

    Por que existe:
    - Para resumos, o LLM precisa do corpo em texto puro.
    - Se o email for apenas HTML, esta funcao pode retornar vazio.
      (Nesse caso, voce pode ajustar para converter HTML->texto depois.)
    """
    texts: list[str] = []

    def walk(part: dict[str, Any]) -> None:
        mime_type = part.get("mimeType")
        body = part.get("body") or {}
        data = body.get("data")

        if mime_type == "text/plain" and isinstance(data, str) and data:
            texts.append(b64url_to_text(data))
            return

        parts = part.get("parts")
        if isinstance(parts, list):
            for p in parts:
                if isinstance(p, dict):
                    walk(p)

    walk(payload)
    return "\n".join(t.strip() for t in texts if isinstance(t, str) and t.strip())


async def _to_thread(fn, *args, **kwargs):
    """
    Executa funcao bloqueante em thread.

    Por que existe:
    - google-api-python-client é bloqueante.
    - Nossas tools sao async; usar to_thread evita travar o loop async do MCP.
    """
    return await asyncio.to_thread(fn, *args, **kwargs)


def _quote_gmail_term(value: str) -> str:
    """
    Coloca um termo entre aspas para uso no Gmail search syntax.

    Por que existe:
    - Termos com espaco (ex: "BOX Petiko") precisam de aspas.
    - Aspas internas precisam ser escapadas.
    """
    escaped = value.replace('"', '\\"').strip()
    return f"\"{escaped}\""


def _folder_to_query(folder: str) -> str:
    """
    Converte um nome de pasta/categoria/rotulo para um fragmento de query do Gmail.

    Regras:
    - Se o usuario passar algo ja no formato "in:trash", "label:Foo" ou "category:primary",
      retornamos como veio.
    - Pastas comuns:
      - "Lixeira" -> in:trash
      - "Caixa de entrada" / "Inbox" -> in:inbox
      - "Enviados" -> in:sent
      - "Rascunhos" -> in:draft
      - "Spam" -> in:spam
    - Categorias:
      - "Principal" -> category:primary
      - "Social" -> category:social
      - "Promocoes" -> category:promotions
      - "Atualizacoes" -> category:updates
      - "Foruns" -> category:forums
    - Qualquer outro nome vira label:"<nome>" (rotulo do Gmail).
    """
    raw = folder.strip()
    lowered = raw.casefold()

    if any(lowered.startswith(prefix) for prefix in ("in:", "label:", "category:", "is:")):
        return raw

    folder_map = {
        "lixeira": "in:trash",
        "trash": "in:trash",
        "caixa de entrada": "in:inbox",
        "entrada": "in:inbox",
        "inbox": "in:inbox",
        "enviados": "in:sent",
        "sent": "in:sent",
        "rascunhos": "in:draft",
        "rascunho": "in:draft",
        "draft": "in:draft",
        "spam": "in:spam",
        "principal": "category:primary",
        "primary": "category:primary",
        "social": "category:social",
        "promocoes": "category:promotions",
        "promoções": "category:promotions",
        "promotions": "category:promotions",
        "atualizacoes": "category:updates",
        "atualizações": "category:updates",
        "updates": "category:updates",
        "foruns": "category:forums",
        "fóruns": "category:forums",
        "forums": "category:forums",
    }

    mapped = folder_map.get(lowered)
    if mapped:
        return mapped

    return f"label:{_quote_gmail_term(raw)}"


def _build_gmail_query(
    *,
    folder: str | None = None,
    sender: str | None = None,
    subject: str | None = None,
    query: str | None = None,
) -> str:
    """
    Monta uma query do Gmail combinando filtros comuns.

    Parametros:
    - folder: "Lixeira", "Caixa de entrada", "Principal", ou um rotulo customizado (vira label:"...")
    - sender: valor para from:"..."
    - subject: valor para subject:"..."
    - query: fragmento extra de query (ex: newer_than:14d, after:YYYY/MM/DD before:YYYY/MM/DD)
    """
    parts: list[str] = []

    if isinstance(folder, str) and folder.strip():
        parts.append(_folder_to_query(folder))

    if isinstance(sender, str) and sender.strip():
        parts.append(f"from:{_quote_gmail_term(sender)}")

    if isinstance(subject, str) and subject.strip():
        parts.append(f"subject:{_quote_gmail_term(subject)}")

    if isinstance(query, str) and query.strip():
        parts.append(query.strip())

    return " ".join(parts).strip()


# =========================
# 3) Criacao do servidor MCP
# =========================

# Nome do servidor (aparece para o cliente MCP).
mcp = FastMCP(name="gmail-local-mcp")


# =========================
# 4) Tools (ferramentas MCP)
# =========================

@mcp.tool()
def count_messages(query: str) -> dict[str, Any]:
    """
    Conta (estimativa) de mensagens que batem com uma query do Gmail.

    Como funciona:
    - Usa users().messages().list com maxResults=1.
    - A resposta vem com resultSizeEstimate (um numero aproximado).

    Exemplos de query:
    - "newer_than:7d"
    - "in:inbox newer_than:7d"
    - "from:alguem@gmail.com subject:invoice"
    """
    service = gmail_service()
    resp = (
        service.users()
        .messages()
        .list(userId="me", q=query, maxResults=1)
        .execute()
    )
    return {
        "query": query,
        "resultSizeEstimate": resp.get("resultSizeEstimate"),
    }


@mcp.tool()
def search_messages(query: str, max_results: int = 10) -> dict[str, Any]:
    """
    Busca mensagens pelo Gmail query syntax e retorna IDs.

    Como funciona:
    - Usa users().messages().list(userId="me", q=..., maxResults=...)
    - Retorna lista de {"id":..., "threadId":...}

    Observacao:
    - max_results eh limitado aqui por seguranca/controle.
    """
    service = gmail_service()

    # Limita para evitar abusos/estouro de resposta.
    max_results = int(max_results)
    if max_results < 1:
        max_results = 1
    if max_results > 100:
        max_results = 100

    resp = (
        service.users()
        .messages()
        .list(userId="me", q=query, maxResults=max_results)
        .execute()
    )

    items = []
    for m in resp.get("messages", []) or []:
        if isinstance(m, dict):
            items.append({"id": m.get("id"), "threadId": m.get("threadId")})

    return {
        "query": query,
        "resultSizeEstimate": resp.get("resultSizeEstimate"),
        "messages": items,
    }


@mcp.tool()
def get_message(message_id: str, include_body: bool = False) -> dict[str, Any]:
    """
    Le um email por ID.

    Parametros:
    - message_id: id retornado por search_messages
    - include_body: se True, tenta extrair body (text/plain/html)

    Como funciona:
    - format="metadata" (mais leve) quando include_body=False
    - format="full" quando include_body=True, porque ai precisamos do payload completo
    """
    service = gmail_service()
    fmt = "full" if include_body else "metadata"

    resp = (
        service.users()
        .messages()
        .get(
            userId="me",
            id=message_id,
            format=fmt,
            metadataHeaders=["From", "To", "Cc", "Bcc", "Subject", "Date"],
        )
        .execute()
    )

    payload = resp.get("payload") or {}
    headers = parse_headers(payload.get("headers"))

    result: dict[str, Any] = {
        "id": resp.get("id"),
        "threadId": resp.get("threadId"),
        "labelIds": resp.get("labelIds"),
        "snippet": resp.get("snippet"),
        "internalDate": resp.get("internalDate"),
        "headers": {
            "from": headers.get("from"),
            "to": headers.get("to"),
            "cc": headers.get("cc"),
            "subject": headers.get("subject"),
            "date": headers.get("date"),
        },
    }

    if include_body and isinstance(payload, dict):
        result["body"] = extract_text_from_payload(payload)

    return result


@mcp.tool()
def get_latest_message(query: str, include_body: bool = False) -> dict[str, Any]:
    """
    Retorna a mensagem mais recente que bate com uma query do Gmail.

    Por que esta tool existe:
    - Para perguntas do tipo: "Qual foi o ultimo email que eu recebi hoje?"
    - Em vez do agente ter que fazer search_messages + pegar o primeiro ID + get_message,
      esta tool faz isso em uma unica chamada.

    Como funciona:
    1) messages().list(...) com maxResults=1
       - Por padrao, o Gmail retorna as mensagens mais recentes primeiro.
    2) Se encontrou ID, chama get_message(message_id, include_body)

    Exemplos de query:
    - "newer_than:1d"
    - "in:inbox newer_than:1d"
    - "after:2026/04/29 before:2026/04/30"
    - "category:primary after:2026/04/29 before:2026/04/30"
    """
    service = gmail_service()
    resp = service.users().messages().list(userId="me", q=query, maxResults=1).execute()
    msgs = resp.get("messages", []) or []
    first = msgs[0] if msgs else None
    message_id = first.get("id") if isinstance(first, dict) else None

    if not isinstance(message_id, str) or not message_id:
        return {
            "query": query,
            "found": False,
            "resultSizeEstimate": resp.get("resultSizeEstimate"),
            "message": None,
        }

    message = get_message(message_id=message_id, include_body=include_body)
    return {
        "query": query,
        "found": True,
        "resultSizeEstimate": resp.get("resultSizeEstimate"),
        "message": message,
    }


@mcp.tool()
def trash_message(message_id: str) -> dict[str, Any]:
    """
    Move um email para a Lixeira (equivalente ao "Excluir" no Gmail UI).

    Por que existe:
    - A Gmail API diferencia "trash" (mover para lixeira) de "delete" (remover permanentemente).
    - Esta tool implementa a acao mais segura e reversivel.
    """
    service = gmail_service()
    resp = service.users().messages().trash(userId="me", id=message_id).execute()
    return {"id": resp.get("id"), "threadId": resp.get("threadId"), "labelIds": resp.get("labelIds")}


@mcp.tool()
def delete_message(message_id: str) -> dict[str, Any]:
    """
    Exclui um email permanentemente.

    Atenção:
    - Esta acao nao tem "desfazer".
    - Prefira trash_message quando estiver aprendendo/validando o fluxo.
    """
    service = gmail_service()
    service.users().messages().delete(userId="me", id=message_id).execute()
    return {"deleted": True, "id": message_id}


@mcp.tool()
def trash_by_query(query: str, max_results: int = 50, dry_run: bool = True) -> dict[str, Any]:
    """
    Move para a Lixeira varias mensagens que batem com uma query do Gmail.

    Como usar com seguranca:
    - dry_run=True: apenas lista os IDs que seriam movidos para lixeira.
    - dry_run=False: executa de verdade o "trash".

    Exemplos:
    - query='subject:\"Alerta de segurança\" newer_than:30d'
    - query='from:no-reply@accounts.google.com subject:\"Alerta de segurança\"'
    """
    service = gmail_service()

    max_results = int(max_results)
    if max_results < 1:
        max_results = 1
    if max_results > 200:
        max_results = 200

    search = service.users().messages().list(userId="me", q=query, maxResults=max_results).execute()
    msgs = search.get("messages", []) or []
    ids = [m.get("id") for m in msgs if isinstance(m, dict) and isinstance(m.get("id"), str)]

    if dry_run:
        return {
            "query": query,
            "dry_run": True,
            "matched": search.get("resultSizeEstimate"),
            "selected": len(ids),
            "message_ids": ids,
        }

    trashed: list[str] = []
    errors: list[dict[str, Any]] = []
    for mid in ids:
        if not isinstance(mid, str) or not mid:
            continue
        try:
            service.users().messages().trash(userId="me", id=mid).execute()
            trashed.append(mid)
        except Exception as e:
            errors.append({"id": mid, "error": str(e)})

    return {
        "query": query,
        "dry_run": False,
        "matched": search.get("resultSizeEstimate"),
        "selected": len(ids),
        "trashed": len(trashed),
        "trashed_ids": trashed,
        "errors": errors,
    }


@mcp.tool()
async def list_messages(query: str, max_results: int = 10) -> dict[str, Any]:
    """
    Lista emails a partir de uma query do Gmail, retornando informacoes resumidas.

    Retorno:
    - Uma lista de emails contendo: id, threadId, snippet, subject, from.

    Como a IA deve usar:
    - Sempre use list_messages primeiro para obter os IDs.
    - Depois, use get_email_content(message_id) para ler corpo e resumir.
    - Para excluir/arquivar/remover label em lote, use modify_messages(message_ids, action),
      mas antes mostre ao usuario quantos e quais emails serao afetados e peça confirmação.
    """
    service = gmail_service()

    max_results = int(max_results)
    if max_results < 1:
        max_results = 1
    if max_results > 50:
        max_results = 50

    def do_list():
        return (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=max_results)
            .execute()
        )

    resp = await _to_thread(do_list)
    messages = resp.get("messages", []) or []

    ids: list[str] = []
    thread_ids: dict[str, str] = {}
    for m in messages:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        tid = m.get("threadId")
        if isinstance(mid, str) and mid:
            ids.append(mid)
            if isinstance(tid, str) and tid:
                thread_ids[mid] = tid

    # Para obter subject/from com performance, fazemos gets em lote.
    # A Gmail API via googleapiclient suporta batch HTTP requests.
    fetched: dict[str, dict[str, Any]] = {}

    def fetch_metadata_batch(batch_ids: list[str]) -> None:
        batch = service.new_batch_http_request()

        def callback(request_id, response, exception):
            if exception is not None:
                fetched[request_id] = {"error": str(exception)}
                return
            if not isinstance(response, dict):
                fetched[request_id] = {"error": "Resposta inesperada da Gmail API."}
                return

            payload = response.get("payload") or {}
            headers = parse_headers(payload.get("headers"))
            fetched[request_id] = {
                "snippet": response.get("snippet"),
                "subject": headers.get("subject"),
                "from": headers.get("from"),
            }

        for mid in batch_ids:
            req = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=mid,
                    format="metadata",
                    metadataHeaders=["From", "Subject"],
                )
            )
            batch.add(req, callback=callback, request_id=mid)

        batch.execute()

    # Executa batches de 20 pra evitar requests muito grandes.
    for i in range(0, len(ids), 20):
        chunk = ids[i : i + 20]
        await _to_thread(fetch_metadata_batch, chunk)

    out: list[dict[str, Any]] = []
    for mid in ids:
        meta = fetched.get(mid) or {}
        out.append(
            {
                "id": mid,
                "threadId": thread_ids.get(mid),
                "snippet": meta.get("snippet"),
                "subject": meta.get("subject"),
                "from": meta.get("from"),
                "error": meta.get("error"),
            }
        )

    return {"query": query, "count": len(out), "messages": out}


@mcp.tool()
async def get_email_content(message_id: str) -> dict[str, Any]:
    """
    Retorna o corpo (plain text) de um email, decodificado.

    Como a IA deve usar:
    - Primeiro use list_messages(...) para obter message_id(s).
    - Depois use get_email_content(message_id) para obter o corpo e fazer resumo.

    Tratamento de erro:
    - Se o ID nao existir, retorna {"error": "...", "not_found": True}.
    """
    service = gmail_service()

    def do_get():
        return (
            service.users()
            .messages()
            .get(userId="me", id=message_id, format="full")
            .execute()
        )

    try:
        resp = await _to_thread(do_get)
    except HttpError as e:
        status = getattr(e, "status_code", None) or getattr(getattr(e, "resp", None), "status", None)
        if status == 404:
            return {"message_id": message_id, "not_found": True, "error": "ID de mensagem nao encontrado."}
        return {"message_id": message_id, "error": str(e)}
    except Exception as e:
        return {"message_id": message_id, "error": str(e)}

    payload = resp.get("payload") or {}
    headers = parse_headers(payload.get("headers"))
    body_plain = extract_plain_text_from_payload(payload) if isinstance(payload, dict) else ""

    return {
        "id": resp.get("id"),
        "threadId": resp.get("threadId"),
        "subject": headers.get("subject"),
        "from": headers.get("from"),
        "date": headers.get("date"),
        "body": body_plain,
    }


@mcp.tool()
async def modify_messages(message_ids: list[str], action: str) -> dict[str, Any]:
    """
    Modifica emails em lote (batch).

    Actions suportadas:
    - "trash": move para Lixeira
    - "archive": remove label INBOX (arquiva)
    - "remove_label:<LABEL_ID>": remove um label especifico (ex: remove_label:UNREAD)

    Como a IA deve usar (muito importante):
    - Antes de modificar: use list_messages(...) para listar os emails-alvo e mostrar ao usuario.
    - Peça confirmação explicita do usuario.
    - Só depois chame modify_messages com os IDs.

    Tratamento de erro:
    - Se um ID nao existir, reporta em "errors".
    """
    service = gmail_service()

    ids = [mid for mid in message_ids if isinstance(mid, str) and mid.strip()]
    if not ids:
        return {"action": action, "modified": 0, "errors": [{"error": "Nenhum message_id valido foi fornecido."}]}

    normalized = action.strip().casefold()
    label_to_remove: str | None = None

    if normalized.startswith("remove_label"):
        parts = action.split(":", 1)
        if len(parts) == 2 and parts[1].strip():
            label_to_remove = parts[1].strip()
        normalized = "remove_label"

    if normalized not in ("trash", "archive", "remove_label"):
        return {"action": action, "modified": 0, "errors": [{"error": "Action invalida. Use trash, archive ou remove_label:<LABEL_ID>."}]}

    successes: list[str] = []
    errors: list[dict[str, Any]] = []

    def do_batch(chunk_ids: list[str]) -> None:
        batch = service.new_batch_http_request()

        def callback(request_id, response, exception):
            if exception is not None:
                status = getattr(exception, "status_code", None) or getattr(getattr(exception, "resp", None), "status", None)
                if status == 404:
                    errors.append({"id": request_id, "not_found": True, "error": "ID de mensagem nao encontrado."})
                else:
                    errors.append({"id": request_id, "error": str(exception)})
                return
            successes.append(request_id)

        for mid in chunk_ids:
            if normalized == "trash":
                req = service.users().messages().trash(userId="me", id=mid)
            elif normalized == "archive":
                req = service.users().messages().modify(
                    userId="me",
                    id=mid,
                    body={"removeLabelIds": ["INBOX"]},
                )
            else:
                if not label_to_remove:
                    errors.append({"id": mid, "error": "remove_label exige LABEL_ID. Use remove_label:<LABEL_ID>."})
                    continue
                req = service.users().messages().modify(
                    userId="me",
                    id=mid,
                    body={"removeLabelIds": [label_to_remove]},
                )

            batch.add(req, callback=callback, request_id=mid)

        batch.execute()

    # Faz em batches de 50 para evitar payloads grandes.
    for i in range(0, len(ids), 50):
        chunk = ids[i : i + 50]
        await _to_thread(do_batch, chunk)

    return {
        "action": action,
        "requested": len(ids),
        "modified": len(successes),
        "modified_ids": successes,
        "errors": errors,
    }


@mcp.tool()
async def send_message(to: str, subject: str, body: str) -> dict[str, Any]:
    """
    Envia um email.

    Regras:
    - O campo "to" pode ter multiplos destinatarios separados por virgula.
      Ex: "a@x.com, b@y.com"

    Como a IA deve usar (muito importante):
    - Antes de enviar, revise o conteudo (to/subject/body) e peça confirmação do usuario.
    - Só depois chame send_message.
    """
    service = gmail_service()

    # Normaliza destinatarios: aceita virgula e remove espaços extras.
    recipients = [r.strip() for r in (to or "").split(",") if r.strip()]
    if not recipients:
        return {"error": "Campo 'to' vazio ou invalido."}

    msg = EmailMessage()
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject or ""
    msg.set_content(body or "")

    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

    def do_send():
        return service.users().messages().send(userId="me", body={"raw": raw}).execute()

    try:
        resp = await _to_thread(do_send)
    except Exception as e:
        return {"error": str(e)}

    return {"id": resp.get("id"), "threadId": resp.get("threadId")}


@mcp.tool()
def count_messages_filtered(
    folder: str | None = None,
    sender: str | None = None,
    subject: str | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """
    Conta (estimativa) de emails combinando pasta/categoria/rotulo + remetente + assunto + query extra.

    Exemplos:
    - folder="Lixeira", sender="BOX.Petiko", query="newer_than:14d"
    - folder="Principal", subject="Alerta de segurança", query="after:2026/04/17 before:2026/05/01"
    """
    built_query = _build_gmail_query(folder=folder, sender=sender, subject=subject, query=query)
    return count_messages(query=built_query)


@mcp.tool()
def search_messages_filtered(
    folder: str | None = None,
    sender: str | None = None,
    subject: str | None = None,
    query: str | None = None,
    max_results: int = 10,
) -> dict[str, Any]:
    """
    Busca emails combinando pasta/categoria/rotulo + remetente + assunto + query extra.

    Por que existe:
    - Reduz erros do agente ao montar query manualmente.
    - Permite instrucoes do tipo: "na Lixeira, do remetente X, nas ultimas 2 semanas".
    """
    built_query = _build_gmail_query(folder=folder, sender=sender, subject=subject, query=query)
    return search_messages(query=built_query, max_results=max_results)


@mcp.tool()
def get_latest_message_filtered(
    folder: str | None = None,
    sender: str | None = None,
    subject: str | None = None,
    query: str | None = None,
    include_body: bool = False,
) -> dict[str, Any]:
    """
    Retorna o email mais recente combinando pasta/categoria/rotulo + remetente + assunto + query extra.
    """
    built_query = _build_gmail_query(folder=folder, sender=sender, subject=subject, query=query)
    return get_latest_message(query=built_query, include_body=include_body)

# =========================
# 5) Executar servidor
# =========================


if __name__ == "__main__":
    # Roda o servidor MCP usando transporte STDIO.
    # Isso significa que um "cliente MCP" vai iniciar este processo e conversar via stdin/stdout.
    mcp.run("stdio")

"""
gmail_agent_client.py

O que este arquivo faz (visao geral):
- Implementa o "Agente/Cliente" que:
  1) Inicia o seu servidor MCP local do Gmail (gmail_mcp_server.py) como subprocesso (via STDIO)
  2) Conecta nesse servidor MCP como cliente
  3) Usa um modelo via OpenRouter (API compatível com OpenAI) + LangGraph para:
     - entender a intenção do usuário
     - chamar tools MCP (count_messages, search_messages, get_message, send_email, trash_message)
     - responder ao usuário em pt-BR
  4) Mostra a resposta final em "streaming" (vai aparecendo aos poucos)

Requisitos:
- .env com:
  - OPENROUTER_API_KEY=...
  - OPENAI_API_BASE=https://openrouter.ai/api/v1
  - OPENAI_MODEL=... (ex: nvidia/nemotron-3-super-120b-a12b:free)
- gmail_mcp_server.py no mesmo diretório (servidor MCP local)
- token.json (gerado pelo oauth_gmail.py)

Como rodar:
  python gmail_agent_client.py
"""

import asyncio  # Necessario para rodar funcoes async (MCP e LangGraph usam async).
import datetime as dt
import json  # Para converter argumentos de tool_calls (vem como JSON string).
import os  # Para ler variaveis de ambiente e caminhos.
import re
import sys  # Para descobrir o python atual e iniciar subprocesso do servidor MCP.
from typing import Any, TypedDict, Literal, cast

from dotenv import load_dotenv  # Carrega variaveis do .env para o ambiente.
from langgraph.graph import StateGraph, END  # LangGraph: grafo de estados/fluxo do agente.
from mcp import ClientSession, StdioServerParameters  # Cliente MCP (sessao) + config do servidor STDIO.
from mcp.client.stdio import stdio_client  # Transport STDIO para conectar no servidor MCP local.
from openai import OpenAI  # Cliente OpenAI compativel com OpenRouter (base_url custom).


# =========================
# 1) Config do projeto
# =========================

# Caminho do servidor MCP local (o arquivo que voce criou para expor tools do Gmail).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MCP_SERVER_FILE = os.path.join(BASE_DIR, "gmail_mcp_server.py")


# =========================
# 2) Estado do LangGraph
# =========================

class AgentState(TypedDict):
    """
    Estado compartilhado dentro do LangGraph.

    messages:
      - historico no formato do Chat Completions
      - exemplo: {"role": "user", "content": "..."}

    pending_tool_calls:
      - lista de tool calls retornadas pelo modelo (quando ele decide chamar tools)
      - se vazio/None, nao ha tools a executar
    """
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]] | None
    force_final: bool


# =========================
# 3) Funcoes auxiliares
# =========================

def env(name: str, default: str | None = None) -> str | None:
    """
    Lê variavel de ambiente com um fallback.
    Se existir mas for string vazia, usa default.
    """
    value = os.getenv(name)
    if value is not None and value.strip() == "":
        return default
    return value if value is not None else default


def mcp_tools_to_openai_tools(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """
    Converte tools do MCP (list_tools) para o formato "tools" do Chat Completions (OpenAI/OpenRouter).

    Por que isso existe:
    - O MCP descreve tools com name/description/inputSchema.
    - O LLM espera tools no formato:
      [{"type":"function","function":{"name":...,"description":...,"parameters":...}}]
    """
    tools: list[dict[str, Any]] = []
    for t in mcp_tools:
        name = getattr(t, "name", None)
        if not isinstance(name, str) or not name:
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": getattr(t, "description", "") or "",
                    "parameters": getattr(t, "inputSchema", {}) or {},
                },
            }
        )
    return tools


def tool_result_to_text(result: Any) -> str:
    """
    Converte o resultado do MCP (call_tool) para texto.

    O MCP pode retornar:
    - structuredContent (dict/obj)
    - content (lista de partes, incluindo texto)
    Aqui priorizamos structuredContent; senao, juntamos partes textuais.
    """
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        try:
            return json.dumps(structured, ensure_ascii=False)
        except Exception:
            return str(structured)

    parts = getattr(result, "content", None)
    if isinstance(parts, list) and parts:
        texts: list[str] = []
        for part in parts:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.strip():
                texts.append(text)
        if texts:
            return "\n".join(texts)

    return str(result)


def stream_answer(llm: OpenAI, *, model: str, messages: list[dict[str, Any]]) -> str:
    """
    Gera a resposta final em streaming (vai imprimindo aos poucos).

    Importante:
    - Aqui nao passamos tools, porque esta e a "resposta final" apos as tools.
    - Isso simplifica streaming (tool_calls via streaming eh mais complexo).

    Retorna:
    - O texto completo (para ser armazenado no historico do agente).
    """
    collected: list[str] = []

    sys.stdout.write("\nagente> ")
    sys.stdout.flush()

    try:
        # stream=True faz o OpenRouter mandar a resposta em pedacos.
        stream = llm.chat.completions.create(
            model=model,
            messages=cast(Any, messages),
            stream=True,
        )

        for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not isinstance(choices, list) or not choices:
                continue

            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            piece = getattr(delta, "content", None)
            if not isinstance(piece, str) or not piece:
                piece = getattr(delta, "text", None)

            if isinstance(piece, str) and piece:
                collected.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"\n[erro no streaming: {e}]\n")
        sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()

    text = "".join(collected).strip()
    if text:
        return text

    try:
        resp = llm.chat.completions.create(
            model=model,
            messages=cast(Any, messages),
        )
        choices = getattr(resp, "choices", None)
        msg = choices[0].message if isinstance(choices, list) and choices else None
        fallback_text = getattr(msg, "content", None)
        if isinstance(fallback_text, str) and fallback_text.strip():
            sys.stdout.write(f"agente> {fallback_text.strip()}\n")
            sys.stdout.flush()
            return fallback_text.strip()
    except Exception as e:
        sys.stdout.write(f"agente> Erro ao obter resposta do modelo: {e}\n")
        sys.stdout.flush()

    return "Nao consegui obter uma resposta do modelo agora. Tente novamente."

def _extract_folder(text: str) -> str | None:
    lowered = text.casefold()
    m = re.search(r'(?:pasta|folder|categoria)\s+"([^"]+)"', text, flags=re.IGNORECASE)
    if m:
        v = m.group(1).strip()
        return v if v else None

    if "lixeira" in lowered:
        return "Lixeira"
    if "principal" in lowered:
        return "Principal"
    if "caixa de entrada" in lowered or "inbox" in lowered:
        return "Caixa de entrada"
    if "spam" in lowered:
        return "Spam"
    if "enviados" in lowered:
        return "Enviados"
    if "rascunhos" in lowered or "rascunho" in lowered:
        return "Rascunhos"
    return None


def _extract_sender(text: str) -> str | None:
    m = re.search(r'(?:remetente|from)\s+"([^"]+)"', text, flags=re.IGNORECASE)
    if m:
        v = m.group(1).strip()
        return v if v else None
    return None


def _extract_subject(text: str) -> str | None:
    m = re.search(r'(?:assunto|subject)\s+"([^"]+)"', text, flags=re.IGNORECASE)
    if m:
        v = m.group(1).strip()
        return v if v else None
    return None


def _parse_date_br(value: str) -> dt.date | None:
    try:
        d, m, y = value.split("/")
        return dt.date(int(y), int(m), int(d))
    except Exception:
        return None


def _format_date_ymd(d: dt.date) -> str:
    return f"{d.year:04d}/{d.month:02d}/{d.day:02d}"


def _extract_query_extra(text: str) -> str | None:
    lowered = text.casefold()
    dates = re.findall(r"\b(\d{2}/\d{2}/\d{4})\b", text)
    parsed = [_parse_date_br(x) for x in dates]
    parsed = [d for d in parsed if d is not None]

    if "ultimas duas semanas" in lowered or "últimas duas semanas" in lowered:
        if parsed:
            start = parsed[0]
            end = start + dt.timedelta(days=14)
            return f"after:{_format_date_ymd(start)} before:{_format_date_ymd(end)}"
        return "newer_than:14d"

    if "hoje" in lowered and parsed:
        day = parsed[0]
        nxt = day + dt.timedelta(days=1)
        return f"after:{_format_date_ymd(day)} before:{_format_date_ymd(nxt)}"

    if len(parsed) == 1 and ("em" in lowered or "no dia" in lowered):
        day = parsed[0]
        nxt = day + dt.timedelta(days=1)
        return f"after:{_format_date_ymd(day)} before:{_format_date_ymd(nxt)}"

    return None


def _is_count_question(text: str) -> bool:
    lowered = text.casefold()
    return any(k in lowered for k in ("quantos", "quantas", "quantidade", "contar", "conte "))


def _should_force_filtered_count(text: str) -> bool:
    if not _is_count_question(text):
        return False
    lowered = text.casefold()
    return any(k in lowered for k in ("lixeira", "principal", "pasta", "categoria", "inbox", "caixa de entrada", "spam", "enviados", "rascunhos", "remetente", "assunto"))


def _forced_tool_call_for_text(text: str) -> dict[str, Any] | None:
    if not _should_force_filtered_count(text):
        return None

    folder = _extract_folder(text)
    sender = _extract_sender(text)
    subject = _extract_subject(text)
    query = _extract_query_extra(text)

    args: dict[str, Any] = {"folder": folder, "sender": sender, "subject": subject, "query": query}
    args = {k: v for k, v in args.items() if v is not None}

    return {"name": "count_messages_filtered", "arguments": json.dumps(args, ensure_ascii=False)}


# =========================
# 4) Construcao do grafo
# =========================

def build_graph(*, llm: OpenAI, model: str, tools: list[dict[str, Any]], session: ClientSession):
    """
    Constroi o grafo LangGraph com 3 etapas:
    - plan: chama o LLM com tools habilitadas para decidir se vai usar tools
    - act: executa tools MCP (quando o LLM pediu)
    - final: gera resposta final em streaming (sem tools) e encerra

    Observacao:
    - O session MCP e o conjunto de tools sao capturados por closure para os nodes.
    """

    async def plan_node(state: AgentState) -> AgentState:
        """
        Node "plan":
        - Chama o LLM com tools habilitadas.
        - Se o LLM retornar tool_calls, salva em pending_tool_calls e adiciona a msg assistant com tool_calls.
        - Se nao retornar tool_calls, sinaliza que nao ha tools e vai para o node final.
        """
        messages = state["messages"]

        last_user = None
        if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
            last_user = messages[-1].get("content")
        if isinstance(last_user, str):
            forced = _forced_tool_call_for_text(last_user)
            if forced is not None:
                tc_id = "forced-1"
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": forced["name"], "arguments": forced["arguments"]},
                            }
                        ],
                    }
                )
                return {
                    "messages": messages,
                    "pending_tool_calls": [{"id": tc_id, "name": forced["name"], "arguments": forced["arguments"]}],
                    "force_final": True,
                }

        # Chamada nao-streaming aqui porque precisamos ler tool_calls (decisao).
        resp = llm.chat.completions.create(
            model=model,
            messages=cast(Any, messages),
            tools=cast(Any, tools),
            tool_choice="auto",
        )

        choices = getattr(resp, "choices", None)
        if not isinstance(choices, list) or not choices:
            # Falha rara: resposta sem choices. Guardamos info e seguimos para final.
            messages.append({"role": "assistant", "content": "Erro: resposta do modelo sem choices."})
            return {"messages": messages, "pending_tool_calls": None, "force_final": False}

        msg = choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)

        if tool_calls:
            # Registramos a mensagem do assistente COM os tool_calls no formato esperado.
            messages.append(
                {
                    "role": "assistant",
                    "content": getattr(msg, "content", None),
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            # Armazenamos os tool_calls para o node act executar.
            pending = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in tool_calls
            ]
            return {"messages": messages, "pending_tool_calls": pending, "force_final": False}

        # Se nao houve tool_calls, seguimos para final.
        return {"messages": messages, "pending_tool_calls": None, "force_final": False}

    async def act_node(state: AgentState) -> AgentState:
        """
        Node "act":
        - Executa cada tool solicitada pelo LLM no servidor MCP.
        - Adiciona a resposta de cada tool como message role=tool.
        """
        messages = state["messages"]
        pending = state.get("pending_tool_calls") or []

        for call in pending:
            tool_call_id = call["id"]
            tool_name = call["name"]
            raw_args = call.get("arguments") or "{}"

            # Argumentos chegam como JSON string.
            try:
                tool_args = json.loads(raw_args)
            except Exception:
                tool_args = {}

            # Executa a tool no MCP.
            try:
                result = await session.call_tool(tool_name, tool_args)
                content = tool_result_to_text(result)
            except Exception as e:
                content = f"Erro ao executar tool {tool_name}: {e}"

            # Mensagem de tool precisa ter tool_call_id para o modelo associar ao call correto.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": tool_name,
                    "content": content,
                }
            )

        # Depois de executar, limpamos pending_tool_calls.
        return {"messages": messages, "pending_tool_calls": None, "force_final": state.get("force_final", False)}

    async def final_node(state: AgentState) -> AgentState:
        """
        Node "final":
        - Gera a resposta final em streaming (sem tools).
        - Adiciona a resposta ao historico e encerra.
        """
        messages = state["messages"]
        final_text = stream_answer(llm, model=model, messages=messages)
        messages.append({"role": "assistant", "content": final_text})
        return {"messages": messages, "pending_tool_calls": None, "force_final": False}

    def route_after_plan(state: AgentState) -> Literal["act", "final"]:
        """
        Roteador condicional:
        - Se o LLM pediu tools: vai para act
        - Caso contrario: vai para final
        """
        return "act" if state.get("pending_tool_calls") else "final"

    def route_after_act(state: AgentState) -> Literal["plan", "final"]:
        return "final" if state.get("force_final") else "plan"

    # Monta o grafo.
    graph = StateGraph(AgentState)

    # Adiciona nodes.
    graph.add_node("plan", plan_node)
    graph.add_node("act", act_node)
    graph.add_node("final", final_node)

    # Entry point: sempre começa planejando.
    graph.set_entry_point("plan")

    # Se plan pediu tools, vai para act; senao, vai para final.
    graph.add_conditional_edges("plan", route_after_plan, {"act": "act", "final": "final"})

    graph.add_conditional_edges("act", route_after_act, {"plan": "plan", "final": "final"})

    # Depois de final, termina.
    graph.add_edge("final", END)

    return graph.compile()


# =========================
# 5) Loop de chat
# =========================

async def main() -> None:
    """
    Fluxo principal do agente:
    - Carrega .env
    - Conecta ao servidor MCP local (subprocesso)
    - Descobre tools via MCP
    - Cria o grafo LangGraph
    - Faz loop lendo input do usuario e invocando o grafo
    """
    load_dotenv()

    # --- Config do OpenRouter/OpenAI compat ---
    api_key = env("OPENROUTER_API_KEY") or env("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Defina OPENROUTER_API_KEY no .env")

    base_url = env("OPENAI_API_BASE") or "https://openrouter.ai/api/v1"
    model = env("OPENAI_MODEL")
    if not model:
        raise RuntimeError("Defina OPENAI_MODEL no .env")

    # Cliente OpenAI apontando para OpenRouter.
    llm = OpenAI(base_url=base_url, api_key=api_key)

    # Mensagem de sistema: orienta idioma e comportamento.
    system_prompt = (
        "Voce eh um assistente de email.\n"
        "Responda sempre em portugues brasileiro (pt-BR).\n"
        "Use as ferramentas MCP para interagir com o Gmail quando necessario.\n"
        "Quando for fazer acoes destrutivas (ex: apagar), pergunte confirmacao antes.\n"
        "Quando precisar contar ou filtrar por pasta/remetente/assunto, prefira count_messages_filtered/search_messages_filtered.\n"
        "Quando o usuario pedir o ultimo email (mais recente), prefira get_latest_message_filtered.\n"
        "Mapeamento de pastas/categorias (exemplos):\n"
        "- folder='Lixeira' -> in:trash\n"
        "- folder='Caixa de entrada' -> in:inbox\n"
        "- folder='Enviados' -> in:sent\n"
        "- folder='Rascunhos' -> in:draft\n"
        "- folder='Spam' -> in:spam\n"
        "- folder='Principal' -> category:primary\n"
        "Se o usuario citar um rotulo/pasta customizada, passe em folder exatamente como foi dito.\n"
        "Para 'hoje', prefira queries do tipo: newer_than:1d ou after:YYYY/MM/DD before:YYYY/MM/DD.\n"
        "Para periodo 'ultimas 2 semanas desde 17/04/2026', use query='after:2026/04/17 before:2026/05/01'.\n"
    )

    # Historico de conversa que o LangGraph carrega no estado.
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    # --- Config do MCP (rodando o servidor local via STDIO) ---
    if not os.path.exists(MCP_SERVER_FILE):
        raise FileNotFoundError(f"Servidor MCP nao encontrado em: {MCP_SERVER_FILE}")

    # Isso inicia o gmail_mcp_server.py como subprocesso e conecta via stdin/stdout.
    server_params = StdioServerParameters(
        command=sys.executable,  # Usa o mesmo Python que esta rodando este cliente.
        args=[MCP_SERVER_FILE],  # Rodamos o servidor MCP (ele faz mcp.run("stdio")).
        env={**os.environ},  # Repassa env atual (inclui .env ja carregado).
    )

    # Abre o transporte STDIO e cria uma sessao MCP.
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Handshake MCP
            await session.initialize()

            # Descobre tools disponiveis no servidor.
            tools_response = await session.list_tools()
            tools = mcp_tools_to_openai_tools(tools_response.tools)

            # Monta o grafo LangGraph (captura llm/model/tools/session).
            app = build_graph(llm=llm, model=model, tools=tools, session=session)

            print("Agente pronto. Digite sua pergunta. Para sair: /quit")

            while True:
                user_text = input("\nvoce> ").strip()
                if not user_text:
                    continue
                if user_text.lower() in ("/quit", "/exit"):
                    break

                # Adiciona msg do usuario ao historico.
                messages.append({"role": "user", "content": user_text})

                # Executa o grafo a partir do estado atual.
                # Ele vai: plan -> (act -> plan)* -> final -> END
                state: AgentState = {"messages": messages, "pending_tool_calls": None, "force_final": False}
                state = cast(AgentState, await app.ainvoke(state))

                # Mantemos o historico atualizado para o proximo turno.
                messages = state["messages"]


if __name__ == "__main__":
    asyncio.run(main())

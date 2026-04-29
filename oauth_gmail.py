"""oauth_gmail.py

Objetivo:
- Gerar (ou atualizar) um arquivo token.json usando OAuth 2.0.
- Esse token.json e o que permite o seu programa acessar sua conta Gmail via Gmail API.

Arquivos envolvidos:
- credentials.json: vem do Google Cloud Console (OAuth Client ID). Identifica o seu app.
- token.json: sera criado pelo script. Contem as credenciais de acesso (access_token e refresh_token).
"""

import os  # Biblioteca padrao para lidar com caminhos e verificar arquivos no sistema.

# Fluxo OAuth para apps "Desktop" (abre o navegador e recebe o callback via localhost).
from google_auth_oauthlib.flow import InstalledAppFlow

# Necessario para refresh do token (renovacao automatica quando expira).
from google.auth.transport.requests import Request

# Tipos de credenciais:
# - BaseCredentials: interface generica (boa para tipagem, Pylance para de reclamar)
# - OAuthCredentials: credencial concreta que tem .to_json(), usada para salvar token.json
from google.auth.credentials import Credentials as BaseCredentials
from google.oauth2.credentials import Credentials as OAuthCredentials

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Pasta onde este arquivo esta (diretorio do projeto).
CREDS_FILE = os.path.join(BASE_DIR, "credentials.json")  # Caminho para o arquivo credentials.json.
TOKEN_FILE = os.path.join(BASE_DIR, "token.json")  # Caminho onde vamos salvar o token.json.

# Escopos (permissoes) solicitados ao Google.
# "https://mail.google.com/" e o mais amplo do Gmail (ler/enviar/modificar).
SCOPES = ["https://mail.google.com/"]

def main() -> None:
    """Executa o fluxo OAuth e grava token.json.

    Passos (alto nivel):
    1) Checa se credentials.json existe.
    2) Se token.json existir, carrega.
    3) Se estiver invalido, tenta refresh (sem navegador) ou roda login (com navegador).
    4) Salva token.json.
    """

    # 1) Sem credentials.json nao existe "client_id/client_secret" e nao ha como iniciar OAuth.
    if not os.path.exists(CREDS_FILE):
        raise FileNotFoundError(f"credentials.json nao encontrado em: {CREDS_FILE}")

    # 2) Variavel que guardara as credenciais.
    creds: BaseCredentials | None = None

    # 3) Se ja existe token.json, tentamos reutilizar.
    if os.path.exists(TOKEN_FILE):
        creds = OAuthCredentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    # 4) Se nao temos credenciais, ou elas nao sao validas, precisamos obter/renovar.
    if not creds or not creds.valid:
        # 4.1) Se expirou mas tem refresh_token, renova sem abrir navegador.
        if creds and creds.expired and getattr(creds, "refresh_token", None):
            creds.refresh(Request())
        else:
            # 4.2) Caso contrario, inicia o fluxo interativo via navegador.
            flow = InstalledAppFlow.from_client_secrets_file(CREDS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)

    # 5) Para salvar token.json, precisamos que seja OAuthCredentials (tem to_json()).
    if not isinstance(creds, OAuthCredentials):
        raise TypeError("Credenciais geradas nao sao OAuthCredentials; nao e possivel salvar token.json.")

    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(creds.to_json())

    # 6) Saida didatica para voce conferir se esta pronto para usar a Gmail API.
    print("OAuth concluido com sucesso!")
    print(f"Token salvo em: {TOKEN_FILE}")
    print("Possui refresh_token:", bool(creds.refresh_token))
    print("Escopos concedidos:")
    for scope in creds.scopes or []:
        print("-", scope)


if __name__ == "__main__":
    main()
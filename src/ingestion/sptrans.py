import os
import time
import logging
from typing import Dict, Any, Optional
import requests
from dotenv import load_dotenv

# Configuração básica de logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()


class SPTransClient:
    """
    Cliente para consumo da API Olho Vivo v2.1 da SPTrans.
    Documentação oficial: https://www.sptrans.com.br/desenvolvedores
    """

    BASE_URL = "https://api.olhovivo.sptrans.com.br/v2.1"

    def __init__(self, token: Optional[str] = None):
        self.token = token or os.getenv("SPTRANS_API_TOKEN")
        if not self.token:
            raise ValueError(
                "Token da SPTrans não informado. Configure a variável SPTRANS_API_TOKEN no .env "
                "ou passe o token diretamente ao instanciar o cliente."
            )
        self.session = requests.Session()
        self.is_authenticated = False

    def authenticate(self) -> bool:
        """Autentica a sessão junto à API da SPTrans utilizando o token cadastrado."""
        url = f"{self.BASE_URL}/Login/Autenticar?token={self.token}"
        try:
            response = self.session.post(url, timeout=15)
            response.raise_for_status()
            # A API retorna 'true' em texto puro quando o token é válido
            if response.text.strip().lower() == "true":
                self.is_authenticated = True
                logger.info("Autenticado na API Olho Vivo com sucesso.")
                return True
            else:
                logger.error("Token rejeitado pela API Olho Vivo.")
                self.is_authenticated = False
                return False
        except requests.RequestException as e:
            logger.error(f"Erro ao autenticar na SPTrans: {e}")
            self.is_authenticated = False
            return False

    def _ensure_authenticated(self):
        if not self.is_authenticated:
            if not self.authenticate():
                raise ConnectionError("Falha ao autenticar na API Olho Vivo da SPTrans.")

    def get_fleet_positions(self) -> Dict[str, Any]:
        """
        Retorna a posição GPS em tempo real de toda a frota operante de ônibus.
        Endpoint: GET /Posicao
        """
        self._ensure_authenticated()
        url = f"{self.BASE_URL}/Posicao"
        response = self.session.get(url, timeout=25)
        response.raise_for_status()
        return response.json()

    def get_corridors(self) -> list:
        """
        Retorna a lista de corredores inteligentes de ônibus de São Paulo.
        Endpoint: GET /Corredor
        """
        self._ensure_authenticated()
        url = f"{self.BASE_URL}/Corredor"
        response = self.session.get(url, timeout=15)
        response.raise_for_status()
        return response.json()

    def get_line_positions(self, line_code: int) -> Dict[str, Any]:
        """
        Retorna os veículos em tempo real de uma linha específica.
        Endpoint: GET /Posicao/Linha?codigoLinha={codigoLinha}
        """
        self._ensure_authenticated()
        url = f"{self.BASE_URL}/Posicao/Linha?codigoLinha={line_code}"
        response = self.session.get(url, timeout=15)
        response.raise_for_status()
        return response.json()


if __name__ == "__main__":
    # Teste rápido se executado diretamente
    print("Iniciando teste do cliente SPTrans...")
    try:
        client = SPTransClient()
        if client.authenticate():
            corredores = client.get_corridors()
            print(f"Total de corredores monitorados obtidos: {len(corredores)}")
            frota = client.get_fleet_positions()
            print(f"Horário do ping da frota: {frota.get('hr')} | Total de linhas com veículos: {len(frota.get('l', []))}")
    except ValueError as ve:
        print(f"Aviso: {ve}")

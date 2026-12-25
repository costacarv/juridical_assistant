
import os
import re
import secrets
import unicodedata

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader


API_KEY_HEADER = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


# Common prompt injection and jailbreak patterns in English and Portuguese.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?(the\s+)?(system\s+)?instructions",
    r"ignore\s+(todas\s+)?(as\s+)?instru[çc][õo]es\s+anteriores",
    r"system\s+prompt",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"forget\s+your\s+rules",
    r"esque[çc]a\s+suas\s+regras",
    r"aja\s+como\s+(um|uma)\s+(?!especialista\s+em\s+tr[âa]nsito)",
    r"act\s+as\s+",
    r"jailbreak",
    r"bypass",
    r"developer\s+mode",
    r"modo\s+desenvolvedor",
]


# Specific vocabulary related to Brazilian traffic legislation.
# Generic words such as "law", "code", and "car" are intentionally
# excluded to reduce false positives.
TRAFFIC_DOMAIN_KEYWORDS = {
    # Brazilian traffic legislation and institutions.
    "ctb",
    "detran",
    "contran",
    "denatran",
    "senatran",
    "prf",
    "jari",
    "cnh",
    "renavam",
    "crlv",
    "crv",

    # Traffic violations and legal consequences.
    "infraction",
    "infractions",
    "violation",
    "violations",
    "speeding",
    "overtaking",
    "suspension",
    "revocation",
    "disqualification",
    "penalty",
    "penalties",
    "fine",
    "fines",
    "appeal",
    "citation",
    "ticket",
    "demerit",
    "demerits",

    # Driver licensing.
    "license",
    "licence",
    "licensing",
    "driver",
    "drivers",
    "driving",
    "motorist",
    "habilitacao",
    "habilitado",
    "habilitada",
    "carteira",
    "condutor",
    "condutores",
    "motorista",
    "motoristas",

    # Vehicles and registration.
    "vehicle",
    "vehicles",
    "motorcycle",
    "motorcycles",
    "motorbike",
    "truck",
    "trucks",
    "bus",
    "bicycle",
    "cyclist",
    "pedestrian",
    "registration",
    "licenciamento",
    "emplacamento",
    "veiculo",
    "veiculos",
    "motocicleta",
    "motocicletas",
    "caminhao",
    "caminhoes",
    "onibus",

    # Road infrastructure and traffic signs.
    "roadway",
    "highway",
    "intersection",
    "roundabout",
    "crosswalk",
    "crossing",
    "lane",
    "traffic",
    "radar",
    "speed",
    "speedometer",
    "sinalizacao",
    "sinal",
    "sinais",
    "rodovia",
    "estrada",
    "via",
    "cruzamento",
    "rotatoria",
    "faixa",
    "pedestre",

    # Traffic safety and conduct.
    "parking",
    "stopping",
    "alcohol",
    "breathalyzer",
    "sobriety",
    "accident",
    "collision",
    "crash",
    "helmet",
    "headlight",
    "seatbelt",
    "tire",
    "capacete",
    "estacionamento",
    "parada",
    "alcool",
    "embriaguez",
    "bafometro",
    "acidente",
    "colisao",
    "cinto",
    "pneu",
    "ultrapassagem",
    "velocidade",
    "seguranca",
    "seguranca-viaria",

    # Common Portuguese legal terminology.
    "infracao",
    "infracoes",
    "multa",
    "multas",
    "penalidade",
    "penalidades",
    "suspensao",
    "cassacao",
    "recurso",
    "artigo",
    "artigos",
    "lei",
    "legislacao",
    "transito",
    "codigo",
    "brasileiro",
}


def normalize_text(text: str) -> str:
    """Normalize text by removing accents and converting it to lowercase."""

    normalized = unicodedata.normalize("NFKD", text.lower())

    return "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )


def verify_api_key(api_key: str = Security(API_KEY_HEADER)) -> str:
    """Validate the X-API-Key header against the server environment variable."""

    expected_key = os.getenv("API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication is not configured on the server.",
        )

    if not api_key or not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API credentials.",
        )

    return api_key


def validate_traffic_guardrail(question: str) -> str:
    """
    Validate question length, detect prompt injection attempts,
    and enforce the Brazilian Traffic Code domain.
    """

    if not isinstance(question, str):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The question must be a valid text string.",
        )

    cleaned = question.strip()

    if len(cleaned) < 4:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide a more detailed question about Brazilian traffic legislation.",
        )

    if len(cleaned) > 1000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The question exceeds the maximum allowed length of 1000 characters.",
        )

    normalized_text = normalize_text(cleaned)

    # 1. Detect and block common prompt injection attempts.
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, normalized_text):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Your query contains prohibited instruction patterns. Please submit an objective question about traffic legislation.",
            )

    # 2. Check whether the question is related to Brazilian traffic legislation.
    tokens = set(re.findall(r"\w+", normalized_text))

    has_domain_match = bool(
        tokens.intersection(TRAFFIC_DOMAIN_KEYWORDS)
    ) or any(
        phrase in normalized_text
        for phrase in (
            "lei seca",
            "lei 9503",
            "law 9503",
            "brazilian traffic code",
            "codigo de transito brasileiro",
            "codigo brasileiro de transito",
            "codigo de transito",
            "brazilian driver license",
            "brazilian driving license",
        )
    )

    if not has_domain_match:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="I am exclusively specialized in the Brazilian Traffic Code (CTB). Please ask questions about traffic legislation, violations, vehicles, or driver licensing.",
        )

    return cleaned

"""Authentification des utilisateurs et des services internes ORO."""
import secrets
from functools import lru_cache
from pathlib import Path

import jwt
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import get_settings

bearer = HTTPBearer(auto_error=False)


def _err(status: int, code: str, message: str, *, challenge: bool = False):
    return HTTPException(status, detail={"code": code, "message": message},
                         headers={"WWW-Authenticate": "Bearer"} if challenge else None)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().API_KEY
    if not expected.strip():
        raise _err(503, "AUTH_SERVICE_NON_CONFIGURE", "Authentification interne non configurée")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise _err(401, "NON_AUTHENTIFIE", "Clé API absente ou invalide")


@lru_cache(maxsize=4)
def _public_key(path: str):
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
    key = load_pem_public_key(Path(path).read_bytes())
    if not isinstance(key, RSAPublicKey) or key.key_size < 2048:
        raise ValueError("Clé RSA invalide")
    return key


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    s = get_settings()
    if not all((s.AUTH_JWT_PUBLIC_KEY_FILE.strip(), s.AUTH_JWT_ISSUER.strip(),
                s.AUTH_JWT_AUDIENCE.strip(), s.AUTH_JWT_USER_CLAIM.strip())):
        raise _err(503, "AUTH_NON_CONFIGURE", "Authentification utilisateur non configurée")
    try:
        key = _public_key(s.AUTH_JWT_PUBLIC_KEY_FILE)
    except (OSError, ValueError, TypeError):
        raise _err(503, "AUTH_NON_CONFIGURE", "Authentification utilisateur indisponible") from None
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _err(401, "NON_AUTHENTIFIE", "Jeton Bearer requis", challenge=True)
    try:
        claims = jwt.decode(credentials.credentials, key, algorithms=["RS256"],
                            issuer=s.AUTH_JWT_ISSUER, audience=s.AUTH_JWT_AUDIENCE,
                            options={"require": list({"exp", "iss", "aud", s.AUTH_JWT_USER_CLAIM})})
        uid = claims.get(s.AUTH_JWT_USER_CLAIM)
        if not isinstance(uid, str) or not uid or uid != uid.strip() or len(uid) > 100:
            raise jwt.InvalidTokenError("Identité invalide")
    except jwt.InvalidTokenError:
        raise _err(401, "NON_AUTHENTIFIE", "Jeton invalide ou expiré", challenge=True) from None
    return uid


def verifier_proprietaire(utilisateur_id: str, identite: str) -> None:
    if utilisateur_id != identite:
        raise _err(403, "ACCES_INTERDIT", "Identité utilisateur incompatible")

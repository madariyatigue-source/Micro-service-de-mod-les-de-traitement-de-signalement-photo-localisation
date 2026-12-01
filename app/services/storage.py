"""Stockage des photos : dossier local (développement) ou Google Drive (contrat avec le mobile).

Format retourné, identique à la réponse attendue par le mobile :
  {"provider": "google_drive", "file_id": "...", "view_url": "https://drive.google.com/file/d/<id>/view"}
"""
import io
import json
import logging
import os
import uuid
from pathlib import Path

from ..config import Settings, get_settings

log = logging.getLogger("oro.storage")


class StorageError(Exception):
    """Le stockage est indisponible ou mal configuré (erreur temporaire : le traitement sera retenté)."""


class StorageBackend:
    provider = "base"

    def save(self, data: bytes, filename: str, content_type: str = "image/jpeg") -> dict:
        raise NotImplementedError

    def read(self, image: dict) -> bytes:
        raise NotImplementedError

    def delete(self, image: dict) -> None:
        raise NotImplementedError

    def _check_provider(self, image: dict) -> None:
        if image.get("provider") != self.provider:
            raise StorageError(f"photo stockée sur '{image.get('provider')}', backend actuel '{self.provider}'")


class LocalStorage(StorageBackend):
    provider = "local"

    def __init__(self, settings: Settings | None = None):
        s = settings or get_settings()
        self.dir = Path(s.LOCAL_UPLOAD_DIR)
        self.base_url = s.PUBLIC_BASE_URL.rstrip("/")
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, file_id: str) -> Path:
        return self.dir / os.path.basename(file_id)        # basename : empêche les chemins du type ../../etc

    def save(self, data, filename, content_type="image/jpeg"):
        file_id = f"{uuid.uuid4().hex}{Path(filename).suffix or '.jpg'}"
        self._path(file_id).write_bytes(data)
        return {"provider": self.provider, "file_id": file_id, "view_url": f"{self.base_url}/uploads/{file_id}"}

    def read(self, image):
        self._check_provider(image)
        try:
            return self._path(image["file_id"]).read_bytes()
        except OSError as exc:
            raise StorageError(f"fichier introuvable : {exc}") from exc

    def delete(self, image):
        self._path(image["file_id"]).unlink(missing_ok=True)


class GoogleDriveStorage(StorageBackend):
    """Google Drive API v3.

    Deux modes d'authentification :
      - compte de service (GDRIVE_SERVICE_ACCOUNT_FILE ou _JSON) : le dossier doit se trouver dans un DRIVE PARTAGÉ,
        car un compte de service n'a pas de quota de stockage sur un « Mon Drive » classique ;
      - OAuth d'un vrai compte (client id, secret et refresh token).
    """
    provider = "google_drive"
    SCOPES = ["https://www.googleapis.com/auth/drive"]

    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        if not self.s.GDRIVE_FOLDER_ID:
            raise StorageError("GDRIVE_FOLDER_ID manquant")
        has_sa = bool(self.s.GDRIVE_SERVICE_ACCOUNT_FILE or self.s.GDRIVE_SERVICE_ACCOUNT_JSON)
        has_oauth = all([self.s.GDRIVE_OAUTH_CLIENT_ID, self.s.GDRIVE_OAUTH_CLIENT_SECRET,
                         self.s.GDRIVE_OAUTH_REFRESH_TOKEN])
        if not (has_sa or has_oauth):
            raise StorageError("identifiants Google Drive manquants (compte de service ou OAuth)")
        self._svc = None

    def _credentials(self):
        if self.s.GDRIVE_SERVICE_ACCOUNT_FILE or self.s.GDRIVE_SERVICE_ACCOUNT_JSON:
            from google.oauth2 import service_account
            if self.s.GDRIVE_SERVICE_ACCOUNT_JSON:
                return service_account.Credentials.from_service_account_info(
                    json.loads(self.s.GDRIVE_SERVICE_ACCOUNT_JSON), scopes=self.SCOPES)
            return service_account.Credentials.from_service_account_file(
                self.s.GDRIVE_SERVICE_ACCOUNT_FILE, scopes=self.SCOPES)
        from google.oauth2.credentials import Credentials
        return Credentials(None, refresh_token=self.s.GDRIVE_OAUTH_REFRESH_TOKEN,
                           client_id=self.s.GDRIVE_OAUTH_CLIENT_ID, client_secret=self.s.GDRIVE_OAUTH_CLIENT_SECRET,
                           token_uri="https://oauth2.googleapis.com/token", scopes=self.SCOPES)

    def _service(self):
        if self._svc is None:
            from googleapiclient.discovery import build
            self._svc = build("drive", "v3", credentials=self._credentials(), cache_discovery=False)
        return self._svc

    def save(self, data, filename, content_type="image/jpeg"):
        try:
            from googleapiclient.http import MediaIoBaseUpload
            svc = self._service()
            media = MediaIoBaseUpload(io.BytesIO(data), mimetype=content_type, resumable=False)
            f = svc.files().create(body={"name": filename, "parents": [self.s.GDRIVE_FOLDER_ID]}, media_body=media,
                                   fields="id", supportsAllDrives=True).execute()
            if self.s.GDRIVE_PUBLIC_LINK:
                svc.permissions().create(fileId=f["id"], body={"type": "anyone", "role": "reader"},
                                         supportsAllDrives=True).execute()
        except Exception as exc:  # noqa: BLE001
            raise StorageError(f"échec du téléversement Google Drive : {exc}") from exc
        return {"provider": self.provider, "file_id": f["id"],
                "view_url": f"https://drive.google.com/file/d/{f['id']}/view"}

    def read(self, image):
        self._check_provider(image)
        try:
            from googleapiclient.http import MediaIoBaseDownload
            req = self._service().files().get_media(fileId=image["file_id"], supportsAllDrives=True)
            buf = io.BytesIO()
            dl = MediaIoBaseDownload(buf, req)
            done = False
            while not done:
                _, done = dl.next_chunk()
            return buf.getvalue()
        except Exception as exc:  # noqa: BLE001
            raise StorageError(f"échec de la lecture Google Drive : {exc}") from exc

    def delete(self, image):
        try:
            self._service().files().delete(fileId=image["file_id"], supportsAllDrives=True).execute()
        except Exception as exc:  # noqa: BLE001
            log.warning("suppression Drive impossible (%s) : %s", image.get("file_id"), exc)


def build_storage(settings: Settings | None = None) -> StorageBackend:
    s = settings or get_settings()
    return GoogleDriveStorage(s) if s.STORAGE_BACKEND == "google_drive" else LocalStorage(s)

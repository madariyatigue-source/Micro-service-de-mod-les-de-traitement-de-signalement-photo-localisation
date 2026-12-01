"""Tests du repository zones : conversions pures et intégration MongoDB réelle."""
from datetime import datetime, timedelta, timezone
from math import degrees

import pytest

from app.config import get_settings
from app.models.zone import Zone, StatutZone
from app.repositories import zones as repo
from app.services.parametres import DELAI_ATTENTE, RAYON_ZONE_M
from app.services.zones import RAYON_TERRE_M

NOW = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
LAT, LON = 3.848, 11.5021


def zone(zid="z1", *, distance=0, created=NOW, statut=StatutZone.EN_ATTENTE):
    return Zone(id=zid, latitude=LAT + degrees(distance / RAYON_TERRE_M),
                longitude=LON, statut=statut, date_creation=created,
                date_modification=NOW)


def test_document_roundtrip():
    original = zone(statut=StatutZone.CONFIRMEE)
    original.nb_valides = 2
    original.utilisateurs_distincts = ["u1", "u2"]
    doc = repo.vers_document(original)
    assert doc["_id"] == "z1"
    assert doc["location"] == {"type": "Point", "coordinates": [LON, LAT]}
    assert doc["statut"] == "confirmee"
    assert repo.depuis_document(doc) == original
    doc["utilisateurs_distincts"].append("u3")
    assert original.utilisateurs_distincts == ["u1", "u2"]


def test_document_dates_normalisees():
    doc = repo.vers_document(zone())
    doc["date_creation"] = NOW.replace(tzinfo=None)
    doc["date_modification"] = NOW.astimezone(timezone(timedelta(hours=1)))
    restored = repo.depuis_document(doc)
    assert restored.date_creation == NOW
    assert restored.date_modification.utcoffset() == timedelta(0)
    assert restored.date_modification == NOW
    assert restored.date_expiration == NOW + DELAI_ATTENTE


@pytest.mark.parametrize("lat,lon", [(91, 0), (0, 181), (float("nan"), 0)])
def test_document_coordonnees_invalides(lat, lon):
    with pytest.raises(ValueError):
        repo.vers_document(Zone("bad", lat, lon))


def test_document_statut_invalide():
    doc = repo.vers_document(zone())
    doc["statut"] = "inconnu"
    with pytest.raises(ValueError):
        repo.depuis_document(doc)


@pytest.mark.parametrize("rayon", [0, -1, float("inf"), float("nan")])
def test_recherche_rayon_invalide(rayon):
    with pytest.raises(ValueError):
        repo.rechercher_zone_proche(LAT, LON, rayon_m=rayon)


def test_upsert_et_lecture(mdb):
    original = zone()
    assert repo.recuperer_zone("absente") is None
    repo.sauvegarder_zone(original)
    assert repo.recuperer_zone("z1") == original
    original.statut = StatutZone.CONFIRMEE
    original.nb_valides = 2
    original.utilisateurs_distincts = ["u1", "u2"]
    repo.sauvegarder_zone(original)
    assert repo.recuperer_zone("z1") == original
    assert mdb[get_settings().COL_ZONES].count_documents({}) == 1


def test_index_geospatial(mdb):
    indexes = mdb[get_settings().COL_ZONES].index_information()
    assert any(("location", "2dsphere") in idx["key"] for idx in indexes.values())


def test_recherche_vide(mdb):
    assert repo.rechercher_zone_proche(LAT, LON) is None


def test_recherche_plus_proche(mdb):
    for zid, d in [("loin", 80), ("proche", 20), ("hors", 130)]:
        repo.sauvegarder_zone(zone(zid, distance=d))
    assert repo.rechercher_zone_proche(LAT, LON).id == "proche"
    assert repo.rechercher_zone_proche(LAT, LON, rayon_m=10) is None


@pytest.mark.parametrize("delta,attendu", [(-1, True), (1, False)])
def test_limite_rayon(mdb, delta, attendu):
    repo.sauvegarder_zone(zone(distance=RAYON_ZONE_M + delta))
    assert (repo.rechercher_zone_proche(LAT, LON) is not None) == attendu


def test_egalite_distance_departage_identifiant(mdb):
    repo.sauvegarder_zone(zone("z-b", distance=20))
    repo.sauvegarder_zone(zone("z-a", distance=20))
    assert repo.rechercher_zone_proche(LAT, LON).id == "z-a"


def test_expiration_filtre_et_ordre(mdb):
    limite = NOW - DELAI_ATTENTE
    for z in [zone("b", created=limite), zone("a", created=limite),
              zone("ancienne", created=limite-timedelta(seconds=1)),
              zone("future", created=limite+timedelta(seconds=1)),
              zone("confirmee", created=limite, statut=StatutZone.CONFIRMEE),
              zone("saturee", created=limite, statut=StatutZone.DEJA_SIGNALEE),
              zone("faible", created=limite, statut=StatutZone.FAIBLE_CONFIANCE)]:
        repo.sauvegarder_zone(z)
    assert [z.id for z in repo.recuperer_zones_expirees(NOW)] == ["ancienne", "a", "b"]


def test_transaction_commit(mdb):
    with mdb.client.start_session() as session:
        with session.start_transaction():
            repo.sauvegarder_zone(zone(), session=session)
            assert repo.recuperer_zone("z1", session=session) is not None
    assert repo.recuperer_zone("z1") is not None


def test_transaction_rollback(mdb):
    repo.sauvegarder_zone(zone())
    with mdb.client.start_session() as session:
        session.start_transaction()
        try:
            repo.sauvegarder_zone(zone("z2"), session=session)
            repo.sauvegarder_zone(zone(statut=StatutZone.CONFIRMEE), session=session)
            assert repo.recuperer_zone("z2", session=session) is not None
            assert repo.recuperer_zone("z1", session=session).statut == StatutZone.CONFIRMEE
        finally:
            session.abort_transaction()
    assert repo.recuperer_zone("z2") is None
    assert repo.recuperer_zone("z1").statut == StatutZone.EN_ATTENTE

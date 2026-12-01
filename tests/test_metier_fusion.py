"""Tests de la logique métier pure, indépendants de MongoDB."""
from datetime import datetime, timedelta, timezone
import pytest
from app.models.signalement_metier import SignalementMetier, StatutSignalement
from app.models.zone import StatutZone
from app.services.decision import traiter_signalement, trouver_ou_creer_zone
from app.services.tokens import calculer_tokens
from app.services.zones import distance_m
from app.workers.job_24h import executer_cycle

T = datetime(2026, 11, 28, tzinfo=timezone.utc)

def signal(i, h=0, user=None):
    return SignalementMetier(str(i), user or f'u{i}', 'photo.jpg', 3.848, 11.5021, T + timedelta(hours=h))

def initial():
    s = signal(1)
    z = trouver_ou_creer_zone(s, [])
    d = traiter_signalement(s, z, maintenant=T)
    assert d[0].statut == StatutSignalement.EN_ATTENTE
    return s, z

@pytest.mark.parametrize('rang, tokens', [(1,10),(2,2),(3,2),(4,2),(5,2),(6,0),(10,0)])
def test_tokens(rang,tokens):
    assert calculer_tokens(rang)==tokens

def test_distance():
    assert distance_m(3.848,11.5021,3.848,11.5021)==0
    assert 110 < distance_m(0,0,0.001,0) < 112

def test_saturation():
    s,z=initial()
    ds=traiter_signalement(signal(2,1),z,[s],T+timedelta(hours=1))
    assert [d.tokens for d in ds]==[10,2]
    for i in range(3,8):
        ds+=traiter_signalement(signal(i,2),z,[],T+timedelta(hours=2))
    assert [d.tokens for d in ds]==[10,2,2,2,2,0,0]
    assert z.nb_valides==5 and z.statut==StatutZone.DEJA_SIGNALEE

def test_retraitement_et_doublon():
    s,z=initial()
    assert traiter_signalement(s,z,[s],T)[0].statut==StatutSignalement.EN_ATTENTE
    assert traiter_signalement(signal(2,1,'u1'),z,[s],T+timedelta(hours=1))[0].raison_rejet=='doublon_utilisateur'
    assert z.utilisateurs_distincts==['u1']

@pytest.mark.parametrize('heure,etat,recompenses',[(23,StatutZone.CONFIRMEE,[10,2]),(24,StatutZone.EN_ATTENTE,[0,0]),(25,StatutZone.EN_ATTENTE,[0,0])])
def test_worker_confirmation(heure,etat,recompenses):
    s,z=initial(); attente={z.id:[s]}; arrivees={z.id:[signal(2,heure)]}
    ds=executer_cycle([z],attente,arrivees,T+timedelta(hours=25))
    assert z.statut==etat and [d.tokens for d in ds]==recompenses
    assert arrivees[z.id]==[]

def test_worker_expiration_et_future():
    s,z=initial(); future=signal(2,26); attente={z.id:[s]}; arrivees={z.id:[future]}
    ds=executer_cycle([z],attente,arrivees,T+timedelta(hours=25))
    assert z.statut==StatutZone.FAIBLE_CONFIANCE and ds[0].raison_rejet=='seul_depuis_24h'
    assert attente[z.id]==[] and arrivees[z.id]==[future]

def test_incoherence():
    s,z=initial()
    with pytest.raises(ValueError): traiter_signalement(signal(2,1),z,[],T+timedelta(hours=1))

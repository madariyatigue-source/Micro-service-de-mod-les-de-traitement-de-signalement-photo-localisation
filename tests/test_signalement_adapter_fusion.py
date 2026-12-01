"""Tests de l'adaptateur à exécuter avec les dépendances du projet."""
from datetime import datetime, timezone
import pytest
from app.models.signalement import Signalement
from app.models.signalement_metier import StatutSignalement
from app.adapters.signalement_adapter import vers_metier, SignalementInvalide


def sig(pipeline='pre_valide', user='u1'):
    return Signalement(id='s1',user_id=user,photo_url='photo.jpg',latitude=3.848,longitude=11.5021,created_at=datetime(2026,11,28),statut_pipeline=pipeline)

@pytest.mark.parametrize('pipeline',['pre_valide','en_cours_dev2'])
def test_nouveau(pipeline):
    s=vers_metier(sig(pipeline),{'signalement_id':'s1','tokens':0})
    assert s.statut==StatutSignalement.EN_ATTENTE and s.date_creation.tzinfo==timezone.utc

@pytest.mark.parametrize('pipeline,tokens',[('en_attente',0),('valide',10)])
def test_rechargement(pipeline,tokens):
    s=vers_metier(sig(pipeline),{'signalement_id':'s1','zone_id':'z1','tokens':tokens})
    assert s.zone_id=='z1' and s.tokens==tokens

@pytest.mark.parametrize('tokens',[-1,True,1.5,'2',2])
def test_tokens_invalides(tokens):
    with pytest.raises(ValueError): vers_metier(sig(),{'signalement_id':'s1','tokens':tokens})

def test_identite():
    with pytest.raises(SignalementInvalide): vers_metier(sig(user=None))

def test_mauvaise_decision():
    with pytest.raises(ValueError): vers_metier(sig(),{'signalement_id':'s2'})

def test_rejet():
    s=vers_metier(sig('rejete'),{'signalement_id':'s1','raison':'PHOTO_MANQUANTE'})
    assert s.raison_rejet=='PHOTO_MANQUANTE'

def test_zone_absente():
    with pytest.raises(ValueError): vers_metier(sig('en_attente'))

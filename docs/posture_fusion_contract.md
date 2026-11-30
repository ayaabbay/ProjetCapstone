# Contrat Posture → Fusion

Le paquet `nannycare.observations.v1` expose un corps `nannycare.body.v1`. Sur la piste active, **`body.posture` est la seule source de la posture courante stabilisée**. Les lecteurs de `nannycare.pose.v1` peuvent continuer à utiliser `legacy_pose` avec ses champs et événements d’origine.

## Règle de consommation

1. Lire le dernier paquet applicable à la session de capture active. Pour joindre des résultats à une même trame, vérifier `frame_id` et `timestamp`. Comparer les compteurs et les temps uniquement au sein de la même session. Un paquet en retard ne doit pas rétablir un état invalidé par un paquet plus récent.
2. Utiliser `body.posture` si `body_status == "available"`, si `body` existe, si `body.body_detected` et `body.posture_available` sont vrais, si `body.subject_id` correspond à la piste active et si l’observation est fraîche. Les seules valeurs utilisables sont `supine`, `prone` et `lateral`.
3. Traiter `unknown`, l’absence du corps ou de détection unique, la perte de suivi et une observation périmée comme une **posture indisponible**. Invalider l’ancienne posture dès qu’un paquet signale la perte du corps, une autre piste ou une autre session. La nouvelle piste doit publier sa propre posture stabilisée. Ne pas reprendre la dernière posture connue ni déduire une posture des événements.
4. Mesurer la fraîcheur à partir de `timestamp`, en secondes depuis l’origine monotone de la session de capture. Le temps de référence de la fusion doit être exprimé sur cette même horloge. **L’âge maximal admissible reste à valider par l’équipe.** Le délai de stabilisation et le seuil de trou entre trames du producteur ne fixent pas cet âge.

`body.posture_available` décrit l’état à l’instant de capture. Il peut encore être vrai dans un paquet devenu périmé. En cas d’abstention publiée, la confiance et la durée sont nulles. `body.position_observation` fournit du contexte géométrique, avec `position_concern=null`. Une posture `prone` ne fournit pas à elle seule une décision de fusion.

## Historique et compatibilité

| Champ | Rôle |
|---|---|
| `body.posture_events` | Événements du stabilisateur, `posture_observed` et `posture_changed`. `timestamp_s` est le temps de publication de la transition sur l’horloge de capture. La piste est celle du corps qui porte l’événement. |
| `body.events` | Événements de suivi, de présence, de qualité et de mouvement, dont `tracking_lost` et `tracking_recovered`. Le consommateur doit déjà invalider la posture au premier paquet qui signale la perte du corps, car `tracking_lost` arrive après confirmation. |
| `legacy_pose.posture` et `legacy_pose.events` | État et historique du pipeline de pose d’origine. Le diagnostic `unknown_posture` reste horodaté ici. Lorsqu’il est émis sur la même trame qu’un `prone` stabilisé, il décrit la voie historique, où le MLP n’est pas appliqué. Les événements historiques de posture restent dans ce flux. |

Les noms et types existants sont conservés. La description exportée par `--describe-contracts` inclut le champ `position_observation` déjà publié et précise le contrat de consommation. Le producteur peut être utilisé sans classificateur expérimental. Dans ce cas, les paquets du pipeline actuel fournissent `unknown` comme posture.

## Exemples locaux régénérés

Les paquets complets de la session se trouvent dans `reports/aya_final/posture_fusion_contract_v1/`. Dans `tracking_loss.json`, l’image SyRIP autorisée répétée donne `prone` à 0,6 s. Le diagnostic `unknown_posture` est présent uniquement dans `legacy_pose.events` à cet instant. La première trame noire à 0,9 s donne `unknown` et une piste nulle. À 1,5 s, `tracking_lost` apparaît dans `body.events`. La piste réacquise à 1,7 s publie `unknown` jusqu’à sa propre stabilisation à 2,3 s.

Pour régénérer ces exemples à partir de la sonde de l’audit local, depuis la racine du projet avec les poids existants

~~~sh
.venv/bin/python -B - <<'PY'
import importlib.util
from pathlib import Path

path = Path("reports/aya_final/preintegration_posture/probe.py").resolve()
spec = importlib.util.spec_from_file_location("audit_probe", path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.OUT = path.parent.parent / "posture_fusion_contract_v1"
probe.OUT.mkdir(exist_ok=True)
probe.main()
probe.save("declared_contract.json", probe.describe_contracts())
PY
~~~

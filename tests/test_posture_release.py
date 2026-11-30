from src.models.posture import PostureStabilizer
from src.models.posture_runtime import position_observation


def test_sustained_lateral_is_experimental_and_independent_of_sleep_inference():
    temporal = PostureStabilizer()
    first = temporal.update(0., "A", ("lateral", .92), observed_fraction=1., adequate=True)
    assert first["posture"]=="unknown"
    for t in (.2,.4,.6,.8,1.,1.2,1.4,1.6):
        out = temporal.update(t,"A",("lateral",.92),observed_fraction=1.,adequate=True)
    packet = position_observation(out,"tracking",experimental=True)
    assert packet["sustained_non_supine_observation"]
    assert packet["position_concern"] is None and packet["sleep_context"]=="unavailable"
    assert packet["classification_status"]=="experimental"
    lost = temporal.update(1.7,None,None,observed_fraction=0.,adequate=False)
    assert lost["posture"]=="unknown"
    recovered = temporal.update(1.8,"B",("prone",.95),observed_fraction=1.,adequate=True)
    assert recovered["posture"]=="unknown"


def test_three_classes_follow_new_observations_only():
    temporal = PostureStabilizer()
    for i,label in enumerate(("supine","prone","lateral")):
        time = i*.8
        for j in range(4):
            result = temporal.update(time+j*.2,"A",(label,.9),observed_fraction=.8,adequate=True)
            assert result["posture"]==(label if j==3 else "unknown")
    assert temporal.update(2.5,"A",("lateral",.9),observed_fraction=.4,adequate=False)["posture"]=="unknown"

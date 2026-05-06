import sys; sys.path.insert(0, '.')
from predictor import run_prediction

low  = dict(company_name="TestLow",  technology_sensing=1.0, ambidexterity=1.0,
            leadership_culture=1.0, sourcing_strategy=1.0, knowledge_sharing=1.0, ecosystem_openness=1.0)
mid  = dict(company_name="TestMid",  technology_sensing=3.0, ambidexterity=3.0,
            leadership_culture=3.0, sourcing_strategy=3.0, knowledge_sharing=3.0, ecosystem_openness=3.0)
high = dict(company_name="TestHigh", technology_sensing=5.0, ambidexterity=5.0,
            leadership_culture=5.0, sourcing_strategy=5.0, knowledge_sharing=5.0, ecosystem_openness=5.0)

for label, sample in [("ALL-1s (expect Collapsed)", low),
                       ("ALL-3s (expect Stagnant)",  mid),
                       ("ALL-5s (expect Thrived)",   high)]:
    r = run_prediction(sample)
    print(f"\n{label}")
    print(f"  outcome       : {r['predicted_outcome']}")
    print(f"  readiness     : {r['readiness_score']}/10")
    print(f"  survival_prob : {r['survival_probability']:.0%}")
    print(f"  risk_level    : {r['risk_level']}")
    print(f"  class_probs   : {r['class_probabilities']}")

from pathlib import Path

import yaml

K8S = Path(__file__).resolve().parents[1] / "k8s"
dep = yaml.safe_load((K8S / "deployment.yaml").read_text(encoding="utf-8"))
svc = yaml.safe_load((K8S / "service.yaml").read_text(encoding="utf-8"))
container = dep["spec"]["template"]["spec"]["containers"][0]


def test_names_image_replicas():
    assert dep["metadata"]["name"] == "mp304-api" and svc["metadata"]["name"] == "mp304-svc"
    assert container["image"] == "mp304-api:1.0" and dep["spec"]["replicas"] == 3


def test_selectors_match_pod_labels():
    labels = dep["spec"]["template"]["metadata"]["labels"]
    assert dep["spec"]["selector"]["matchLabels"].items() <= labels.items()
    assert svc["spec"]["selector"].items() <= labels.items()


def test_ports():
    assert container["ports"][0]["containerPort"] == 8000
    assert svc["spec"]["ports"][0]["port"] == 80 and svc["spec"]["ports"][0]["targetPort"] == 8000


def test_probes_on_health_and_liveness_waits_longer():
    r, l = container["readinessProbe"], container["livenessProbe"]
    assert r["httpGet"]["path"] == l["httpGet"]["path"] == "/health"
    assert l["initialDelaySeconds"] > r["initialDelaySeconds"]

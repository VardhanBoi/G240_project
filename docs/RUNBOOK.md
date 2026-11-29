# Runbook (Ops lead)

## Build and run the container locally
```bash
python scripts/export_champion.py          # make sure models/model.joblib is the champion
docker build -t mp304-api:1.0 .
docker run --rm -p 8000:8000 mp304-api:1.0
python scripts/smoke_test.py               # in another terminal
```
Logs: `docker logs <container>` shows one JSON line per prediction.

## Kubernetes (optional - the files are what is marked)
```bash
kubectl apply --dry-run=client -f k8s/          # syntax check, no cluster needed
# with kind/minikube:  kind load docker-image mp304-api:1.0 && kubectl apply -f k8s/
kubectl get pods -l app=mp304-api               # expect 3
kubectl port-forward svc/mp304-svc 8080:80
```

## Why each choice (viva)
* readiness waits 5 s, liveness 20 s: a slow-starting pod must not be killed before it is ready.
* Service selector `app: mp304-api` equals the pod label, otherwise the Service has no endpoints.
* `imagePullPolicy: IfNotPresent` because the image only exists locally.
* Replicas 3: the client's requirement; a rolling update keeps at least 2 pods answering.

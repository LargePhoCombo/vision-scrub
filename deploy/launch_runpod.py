"""Launch and manage an all-in-one RunPod GPU pod running:
- llama-server (UNSEEN_Gemma_4_26B_NSFW Q6_K + F16 vision mmproj) on :8000
- Vision Scrub Studio (Grounding DINO, DINOv2, MediaPipe, NVENC ffmpeg, Gradio) on :7860
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

GRAPHQL_URL = "https://api.runpod.io/graphql"
IMAGE_NAME = "pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime"
MODEL_ALIAS = "unseen-gemma-4-26b"
POD_NAME = "vision-scrub-all-in-one"
REPO_URL = "https://github.com/LargePhoCombo/vision-scrub.git"

PRIMARY_GPU = "NVIDIA GeForce RTX 5090"
FALLBACK_GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb"

DOCKER_ARGS = (
    'bash -c "apt-get update && apt-get install -y --no-install-recommends '
    'git curl ffmpeg libgl1 libglib2.0-0 ca-certificates && '
    f'([ -d /workspace/vision-scrub/.git ] && git -C /workspace/vision-scrub pull || git clone {REPO_URL} /workspace/vision-scrub) && '
    'exec bash /workspace/vision-scrub/deploy/runpod_all_in_one.sh"'
)


def _gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload: dict = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"{GRAPHQL_URL}?api_key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "vision-scrub/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RunPod HTTP {exc.code}: {body}") from exc
    if "errors" in data and data["errors"]:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data.get("data", {})


def list_pods(api_key: str) -> None:
    query = """
    {
      myself {
        clientBalance
        pods {
          id
          name
          desiredStatus
          costPerHr
          machine { gpuDisplayName }
        }
      }
    }
    """
    data = _gql(api_key, query).get("myself", {})
    print(f"RunPod Balance: ${data.get('clientBalance', 0):.2f}")
    pods = data.get("pods", [])
    if not pods:
        print("No pods found.")
        return
    for p in pods:
        gpu = (p.get("machine") or {}).get("gpuDisplayName") or "unknown"
        print(
            f"- {p['id']} | {p['name']} | {p['desiredStatus']} | "
            f"{gpu} | ${p.get('costPerHr', 0):.2f}/hr"
        )


def pod_status(api_key: str, pod_id: str) -> None:
    query = """
    query Pod($input: PodFilter!) {
      pod(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machine { gpuDisplayName }
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    pod = _gql(api_key, query, {"input": {"podId": pod_id}}).get("pod")
    if not pod:
        print(f"Pod not found: {pod_id}")
        return
    print(json.dumps(pod, indent=2))
    print(f"\nStudio UI URL: https://{pod_id}-7860.proxy.runpod.net")
    print(f"VLM API URL:   https://{pod_id}-8000.proxy.runpod.net/v1")
    print(f"Model ID:      {MODEL_ALIAS}")


def stop_pod(api_key: str, pod_id: str) -> None:
    query = """
    mutation PodStop($input: PodStopInput!) {
      podStop(input: $input) { id desiredStatus }
    }
    """
    res = _gql(api_key, query, {"input": {"podId": pod_id}}).get("podStop")
    print("Stopped pod:", res)


def terminate_pod(api_key: str, pod_id: str) -> None:
    query = """
    mutation PodTerminate($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    _gql(api_key, query, {"input": {"podId": pod_id}})
    print(f"Terminated pod: {pod_id}")


def _deploy_once(
    api_key: str,
    gpu_type_id: str,
    cloud_type: str,
    env_vars: list[dict[str, str]],
) -> dict:
    mutation = """
    mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        imageName
        machine { gpuDisplayName }
      }
    }
    """
    variables = {
        "input": {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 80,
            "containerDiskInGb": 30,
            "gpuTypeId": gpu_type_id,
            "name": POD_NAME,
            "imageName": IMAGE_NAME,
            "dockerArgs": DOCKER_ARGS,
            "ports": "7860/http,8000/http",
            "volumeMountPath": "/workspace",
            "env": env_vars,
        }
    }
    return _gql(api_key, mutation, variables)["podFindAndDeployOnDemand"]


def deploy(api_key: str, cloud_type: str = "SECURE", sleep_s: int = 5) -> int:
    env_vars = [
        {"key": "DEFAULT_BACKEND", "value": "runpod"},
        {"key": "VLLM_BASE_URL", "value": "http://127.0.0.1:8000/v1"},
        {"key": "VLLM_MODEL", "value": MODEL_ALIAS},
        {"key": "VLLM_API_KEY", "value": "EMPTY"},
        {"key": "LLAMA_CACHE", "value": "/workspace/llama_cache"},
        {"key": "HF_HOME", "value": "/workspace/hf_cache"},
    ]
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token:
        env_vars.append({"key": "HF_TOKEN", "value": hf_token})

    plan = [
        (PRIMARY_GPU, cloud_type, 3),
        (FALLBACK_GPU, cloud_type, 3),
    ]
    for gpu_id, cloud_type, max_attempts in plan:
        for attempt in range(1, max_attempts + 1):
            print(f"[{attempt}/{max_attempts}] Trying {gpu_id} ({cloud_type}) ...", flush=True)
            try:
                pod = _deploy_once(api_key, gpu_id, cloud_type, env_vars)
                pod_id = pod["id"]
                gpu_name = (pod.get("machine") or {}).get("gpuDisplayName") or gpu_id
                print("\n=== All-in-One Pod Deployed ===")
                print(f"Pod ID:        {pod_id}")
                print(f"Name:          {pod['name']}")
                print(f"GPU:           {gpu_name} ({cloud_type})")
                print(f"Status:        {pod['desiredStatus']}")
                print(f"Cost:          ${pod.get('costPerHr', 0):.2f}/hr")
                print(f"Image:         {pod['imageName']}")
                print(f"Studio UI URL: https://{pod_id}-7860.proxy.runpod.net")
                print(f"VLM API URL:   https://{pod_id}-8000.proxy.runpod.net/v1")
                print(f"Model ID:      {MODEL_ALIAS}")
                print(f"\nStop later:      uv run python deploy/launch_runpod.py --stop {pod_id}")
                print(f"Terminate later: uv run python deploy/launch_runpod.py --terminate {pod_id}")
                return 0
            except Exception as exc:
                print(f"  Unavailable / error: {exc}", flush=True)
                if attempt < max_attempts:
                    time.sleep(sleep_s)

    print("\nFailed to deploy on both RTX 5090 and PRO 6000 MIG 48GB.", file=sys.stderr)
    return 1


def main() -> int:
    load_dotenv()
    api_key = os.getenv("RUNPOD_API_KEY", "").strip()
    if not api_key:
        print("ERROR: RUNPOD_API_KEY is not set in .env or environment.", file=sys.stderr)
        return 1

    parser = argparse.ArgumentParser(description="Launch/manage all-in-one RunPod pod for Vision Scrub.")
    parser.add_argument("--list", action="store_true", help="List existing RunPod pods and balance.")
    parser.add_argument("--status", metavar="POD_ID", help="Show status of a pod.")
    parser.add_argument("--stop", metavar="POD_ID", help="Stop a running pod.")
    parser.add_argument("--terminate", metavar="POD_ID", help="Terminate (delete) a pod.")
    parser.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY", "ALL"], help="RunPod cloud type.")
    args = parser.parse_args()

    if args.list:
        list_pods(api_key)
        return 0
    if args.status:
        pod_status(api_key, args.status)
        return 0
    if args.stop:
        stop_pod(api_key, args.stop)
        return 0
    if args.terminate:
        terminate_pod(api_key, args.terminate)
        return 0
    return deploy(api_key, cloud_type=args.cloud)


if __name__ == "__main__":
    raise SystemExit(main())

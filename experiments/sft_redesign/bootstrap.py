"""Cache the exact public student and judge snapshots into HF_HOME."""
from huggingface_hub import snapshot_download

for repo, revision in (
    ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
):
    snapshot_download(repo, revision=revision,
                      allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])

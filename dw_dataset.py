
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ai5labsOfficial/ecustfd",
    repo_type="dataset",
    local_dir="dataset/ecustfd"
)

print("Download dataset ECUSTFD berhasil!")

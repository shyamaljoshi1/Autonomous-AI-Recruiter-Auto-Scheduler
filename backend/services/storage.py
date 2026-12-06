"""Resume file storage.

Primary: Neon Object Storage (S3-compatible, branches with the database). Credentials,
endpoint and region come from the AWS-standard env vars Neon injects; Neon requires
path-style addressing. Only the object *key* is stored in Postgres (`s3://bucket/key`);
bytes stay in the bucket and are served via presigned URLs.

Fallback: local disk under RESUME_STORAGE_DIR when no storage credentials are configured.
"""

import re
import uuid
from functools import lru_cache
from pathlib import Path

from backend.config import PROJECT_ROOT, settings

_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
}


@lru_cache
def _s3_client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=settings.aws_endpoint_url_s3,
        region_name=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        config=Config(s3={"addressing_style": "path"}, signature_version="s3v4"),
    )


def _safe_name(filename: str) -> str:
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120] or "resume"


def save_resume(filename: str, data: bytes) -> str:
    """Persist resume bytes; returns a storage URI (`s3://bucket/key` or a local path)."""
    key = f"resumes/{uuid.uuid4()}/{_safe_name(filename)}"
    if settings.object_storage_enabled:
        ext = Path(filename).suffix.lower()
        _s3_client().put_object(
            Bucket=settings.resume_bucket,
            Key=key,
            Body=data,
            ContentType=_CONTENT_TYPES.get(ext, "application/octet-stream"),
        )
        return f"s3://{settings.resume_bucket}/{key}"

    path = PROJECT_ROOT / settings.resume_storage_dir / key.removeprefix("resumes/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def _split_s3_uri(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key


def load_resume(uri: str) -> bytes:
    if uri.startswith("s3://"):
        bucket, key = _split_s3_uri(uri)
        return _s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
    return Path(uri).read_bytes()


def resume_url(uri: str, expires_in: int = 3600) -> str | None:
    """Presigned GET URL for a stored resume (None for local files)."""
    if not uri.startswith("s3://"):
        return None
    bucket, key = _split_s3_uri(uri)
    return _s3_client().generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_in
    )


def delete_resume(uri: str) -> None:
    if uri.startswith("s3://"):
        bucket, key = _split_s3_uri(uri)
        _s3_client().delete_object(Bucket=bucket, Key=key)
    else:
        Path(uri).unlink(missing_ok=True)

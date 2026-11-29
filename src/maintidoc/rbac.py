import csv
import json
from qdrant_client.http import models as qmodels

from maintidoc.config import settings
from maintidoc.schemas import DocumentMeta, UserProfile


def load_users() -> dict[str, UserProfile]:
    raw = json.loads(settings.users_path.read_text(encoding="utf-8"))
    return {uid: UserProfile(**data) for uid, data in raw.items()}


def load_manifest() -> list[DocumentMeta]:
    docs: list[DocumentMeta] = []
    with settings.manifest_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            docs.append(
                DocumentMeta(
                    doc_id=row["doc_id"].strip(),
                    file_path=row["file_path"].strip(),
                    title=row["title"].strip(),
                    equipment_family=row["equipment_family"].strip(),
                    version=row["version"].strip(),
                    status=row["status"].strip(),
                    access_level=row["access_level"].strip(),
                    allowed_roles=[r.strip() for r in row["allowed_roles"].split("|") if r.strip()],
                    language=row["language"].strip(),
                )
            )
    return docs


def get_accessible_documents(user: UserProfile) -> list[DocumentMeta]:
    return [doc for doc in load_manifest() if user.role in doc.allowed_roles]


def build_qdrant_filter(user: UserProfile, include_deprecated: bool = False) -> qmodels.Filter:
    conditions = [
        qmodels.FieldCondition(
            key="allowed_roles",
            match=qmodels.MatchValue(value=user.role),
        )
    ]
    if not include_deprecated:
        conditions.append(
            qmodels.FieldCondition(
                key="status",
                match=qmodels.MatchValue(value="active"),
            )
        )
    return qmodels.Filter(must=conditions)
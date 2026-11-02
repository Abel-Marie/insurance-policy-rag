"""Append-only, PII-redacted audit log of questions and answers (JSON Lines).

Every record stores the redacted question and answer, citations (document / page / section),
verification outcome and latency — enough to reconstruct *why* an answer was given without
storing raw customer text. Raw text is never written. If ``IPR_AUDIT_HMAC_KEY`` is set, an HMAC
of the raw question is stored so repeated questions can be linked without being readable.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from insurance_policy_rag.audit.pii_redactor import Redactor, RegexPIIRedactor
from insurance_policy_rag.generate.schema import PipelineResponse


class AuditLogger:
    def __init__(
        self,
        path: Path,
        redactor: Redactor | None = None,
        hmac_key: str | None = None,
    ) -> None:
        self.path = path
        self.redactor: Redactor = redactor or RegexPIIRedactor()
        key = hmac_key if hmac_key is not None else os.environ.get("IPR_AUDIT_HMAC_KEY")
        self._key = key.encode() if key else None
        self._lock = threading.Lock()

    def record(self, resp: PipelineResponse, user: str | None = None) -> dict[str, Any]:
        question, q_pii = self.redactor.redact(resp.question)
        answer, a_pii = self.redactor.redact(resp.answer)
        entry: dict[str, Any] = {
            "request_id": str(uuid.uuid4()),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "user": self.redactor.redact(user)[0] if user else None,
            "question_redacted": question,
            "answer_redacted": answer,
            "pii_redacted": {k: q_pii.get(k, 0) + a_pii.get(k, 0) for k in {*q_pii, *a_pii}},
            "provider": resp.provider,
            "verified": resp.verified,
            "abstained": resp.abstained,
            "abstain_reason": resp.abstain_reason,
            "premise_corrected": resp.premise_correction is not None,
            "confidence": resp.confidence,
            "citations": [
                {"doc_id": c.doc_id, "page": c.page, "section_path": c.section_path}
                for s in resp.sentences
                for c in s.citations
            ],
            "claims_checked": len(resp.claims),
            "claims_rejected": sum(not c.supported for c in resp.claims),
            "latency_ms": round(resp.latency_ms, 2),
        }
        if self._key is not None:
            entry["question_hmac"] = hmac.new(
                self._key, resp.question.encode(), hashlib.sha256
            ).hexdigest()
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
        return entry

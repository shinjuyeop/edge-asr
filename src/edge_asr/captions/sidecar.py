"""실제 발행 시각과 전사를 유지하는 부분 자막 기록 인코딩."""

from os.path import commonprefix

from edge_asr.artifacts import iter_jsonl


class CaptionSidecar:
    """같은 구간의 직전 표시를 기준으로 접두부를 재사용한다."""

    def __init__(self):
        self.previous = None

    def encode(self, row):
        previous = self.previous
        self.previous = row if row.get("kind") == "partial" else None
        if not self.previous or not previous or previous["segment_id"] != row["segment_id"]:
            return row
        text = row["hypothesis"]
        before = previous["hypothesis"]
        if text.startswith(before):
            length = len(before)
        elif before.startswith(text):
            length = len(text)
        else:
            length = len(commonprefix((before, text)))
        # Keep short records self-contained and offset the extra JSON keys.
        if length < 80 and len(text[:length].encode("utf-8")) < 80:
            return row
        return {
            **{key: value for key, value in row.items() if key != "hypothesis"},
            "prefix_job_id": previous["job_id"],
            "prefix_chars": length,
            "suffix": text[length:],
        }

    def decode(self, row):
        if "prefix_job_id" in row:
            previous = self.previous
            length = row["prefix_chars"]
            if (
                row.get("kind") != "partial"
                or previous is None
                or previous["segment_id"] != row["segment_id"]
                or previous["job_id"] != row["prefix_job_id"]
                or type(length) is not int
                or not 0 < length <= len(previous["hypothesis"])
            ):
                raise ValueError("부분 자막 기록의 접두부 참조를 확인할 수 없습니다.")
            row = {
                **{
                    key: value
                    for key, value in row.items()
                    if key not in ("prefix_job_id", "prefix_chars", "suffix")
                },
                "hypothesis": previous["hypothesis"][:length] + row["suffix"],
            }
        self.previous = row if row.get("kind") == "partial" else None
        return row


def iter_caption_events(path):
    codec = CaptionSidecar()
    for row in iter_jsonl(path):
        if row["type"] == "caption_display":
            yield codec.decode(row)

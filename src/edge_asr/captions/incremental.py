"""영문·숫자와 원문을 보존하며 최근 자막만 다시 띄어 쓴다."""

from os.path import commonprefix


def skeleton(text):
    return "".join(text.split())


def split_at(text, count):
    """공백을 세지 않고 count번째 문자 바로 뒤에서 나눈다."""
    if count == 0:
        return "", text
    for offset, char in enumerate(text, start=1):
        if not char.isspace():
            count -= 1
            if count == 0:
                return text[:offset], text[offset:]
    return text, ""


POLICIES = {"0.28": 0.28, "0.5": 0.5, "1.0": 1.0, "1.5": 1.5, "adaptive": 0.5}


class SpacingSchedule:
    def __init__(self, policy):
        self.policy = policy
        self.previous = None

    def due(self, row):
        segment, published, text = (row[key] for key in ("segment_id", "published_s", "hypothesis"))
        previous = self.previous
        if previous and previous[0] == segment:
            elapsed = published - previous[1]
            if previous[2] == text or elapsed < POLICIES[self.policy]:
                return False
            if self.policy == "adaptive" and elapsed < 1.5:
                change = max(len(text), len(previous[2])) - len(commonprefix((text, previous[2])))
                if change < 8:
                    return False
        self.previous = segment, published, text
        return True


class RecentSpacing:
    recent = 80
    context = 24

    def __init__(self):
        self.state = None

    def propose(self, segment, raw, spacer):
        body = skeleton(raw)
        cut = max(0, len(body) - self.recent)
        # Once displayed, keep the unchanged prefix and reconsider the latest window.
        prefix, _ = split_at(raw, cut)
        if self.state and self.state[0] == segment:
            old, display = self.state[1:]
            keep = min(cut, len(skeleton(commonprefix((raw, old)))))
            frozen, _ = split_at(display, keep)
            _, revised = split_at(prefix, keep)
            prefix = frozen + revised
        start = max(0, cut - self.context)
        _, context = split_at(raw, start)
        context = context.lstrip()
        if len(context) > (self.recent + self.context) * 2:
            return raw, "oversize", 0
        spaced, outcome = spacer(context)
        if outcome == "content_rejected":
            return raw, outcome, len(context)
        _, tail = split_at(spaced, cut - start)
        result = prefix + tail
        if skeleton(result) != body:
            return raw, "content_rejected", len(context)
        return result, "formatted" if result != raw else "unchanged", len(context)

    def remember(self, segment, raw, formatted):
        self.state = segment, raw, formatted

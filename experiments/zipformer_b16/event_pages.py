"""완료된 WAV의 긴 이벤트 목록을 cursor 단위로 복원한다."""

import json
import zlib

PAGE = 128


class EventPages:
    def __init__(self):
        self.pages = []
        self.tail = []

    def __len__(self):
        return len(self.pages) * PAGE + len(self.tail)

    def append(self, event):
        self.tail.append(event)

    def pack(self):
        # 짧은 실행은 그대로 둔다. 마지막 페이지에는 뒤늦게 읽은 행을 이어 붙인다.
        if len(self.tail) < 2 * PAGE:
            return
        end = len(self.tail) // PAGE * PAGE
        packed = []
        for start in range(0, end, PAGE):
            data = json.dumps(
                self.tail[start : start + PAGE], ensure_ascii=False, separators=(",", ":")
            ).encode()
            packed.append(zlib.compress(data, level=1))
        self.pages.extend(packed)
        del self.tail[:end]

    def since(self, cursor):
        start = slice(cursor, None).indices(len(self))[0]
        page, offset = divmod(start, PAGE)
        rows = []
        for compressed in self.pages[page:]:
            rows.extend(json.loads(zlib.decompress(compressed))[offset:])
            offset = 0
        rows.extend(self.tail[max(0, start - len(self.pages) * PAGE) :])
        return rows

    def __iter__(self):
        for compressed in self.pages:
            yield from json.loads(zlib.decompress(compressed))
        yield from self.tail

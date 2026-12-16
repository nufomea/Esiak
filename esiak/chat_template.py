"""대화 출력 템플릿 포맷터 / 파서.  (base 학습에는 쓰지 않음 — 이후 SFT 단계용)

형식
----
    <|시작|><|구분> 사용자
    안녕하세요? <구분|>
    <|구분> 인공지능
    <|도구> 생각
    1과 1을 더해야 해. <도구|>
    1+1=2입니다. <구분|>

* 대화 블록: `<|구분> {화자}\\n{본문} <구분|>\\n`
* 도구 블록(본문 안, 텍스트와 혼용 가능): `<|도구> {도구 이름}\\n{내용} <도구|>`, 블록끼리는 `\\n` 으로 잇는다.
* 특수 토큰은 control symbol 이므로 텍스트 인코딩으로는 생기지 않고, 여기서 id 로 직접 삽입한다.

메시지 표현
-----------
    {"role": "사용자", "content": "안녕하세요?"}
    {"role": "인공지능", "content": [{"type": "tool", "name": "생각", "text": "1과 1을 더해야 해."},
                                    {"type": "text", "text": "1+1=2입니다."}]}
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tokenizer import EOS, SOS, TOOL_CLOSE, TOOL_OPEN, TURN_CLOSE, TURN_OPEN, Tokenizer

ASSISTANT = "인공지능"
USER = "사용자"


def _blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


def render_segments(messages: list[dict], add_sos: bool = True, add_eos: bool = False,
                    generation_role: str | None = None) -> list[str | tuple[str]]:
    """메시지를 (특수 토큰 | 텍스트) 조각 목록으로 만든다.  특수 토큰은 1-튜플 (토큰,) 로 표시."""
    segs: list[str | tuple[str]] = [(SOS,)] if add_sos else []
    for msg in messages:
        segs += [(TURN_OPEN,), f" {msg['role']}\n"]
        for i, b in enumerate(_blocks(msg["content"])):
            if i > 0:
                segs.append("\n")
            if b["type"] == "tool":
                segs += [(TOOL_OPEN,), f" {b['name']}\n{b['text']} ", (TOOL_CLOSE,)]
            elif b["type"] == "text":
                segs.append(b["text"])
            else:
                raise ValueError(f"알 수 없는 블록 타입: {b['type']}")
        segs += [" ", (TURN_CLOSE,), "\n"]
    if generation_role is not None:  # 모델이 이어서 이 화자의 응답을 생성하도록
        segs += [(TURN_OPEN,), f" {generation_role}\n"]
    if add_eos:
        segs.append((EOS,))
    return segs


def render_text(messages: list[dict], **kw) -> str:
    """사람이 읽기 위한 문자열 형태."""
    return "".join(s[0] if isinstance(s, tuple) else s for s in render_segments(messages, **kw))


def encode_chat(tok: Tokenizer, messages: list[dict], add_sos: bool = True, add_eos: bool = False,
                generation_role: str | None = None) -> list[int]:
    ids: list[int] = []
    for s in render_segments(messages, add_sos=add_sos, add_eos=add_eos, generation_role=generation_role):
        if isinstance(s, tuple):
            ids.append(tok.special_ids[s[0]])
        elif s:
            ids += tok.encode(s)
    return ids


@dataclass
class ParsedTurn:
    role: str
    blocks: list[dict] = field(default_factory=list)
    complete: bool = False  # <구분|> 로 닫혔는지 (생성이 중간에 끝나면 False)

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.blocks if b["type"] == "text")


def parse_chat(tok: Tokenizer, ids: list[int], role: str | None = None) -> list[ParsedTurn]:
    """토큰 id 열을 대화 블록으로 나눈다.  role 이 주어지면 이미 `<|구분> {role}\\n` 이 열린 상태(생성 출력)로 본다."""
    # 특수 토큰 기준으로 텍스트 조각 분리
    items: list[int | str] = []
    buf: list[int] = []
    for i in map(int, ids):
        if tok.is_special(i):
            if buf:
                items.append(tok.sp.decode(buf))
                buf = []
            items.append(i)
        else:
            buf.append(i)
    if buf:
        items.append(tok.sp.decode(buf))

    turns: list[ParsedTurn] = []
    cur: ParsedTurn | None = ParsedTurn(role) if role is not None else None
    expect_header = None  # "turn" | "tool": 다음 텍스트의 첫 줄이 화자/도구 이름
    in_tool: dict | None = None

    def add_text(text: str) -> None:
        if cur is None:
            return
        if in_tool is not None:
            in_tool["text"] += text
        elif text.strip("\n "):
            cur.blocks.append({"type": "text", "text": text})

    for it in items:
        if isinstance(it, str):
            if expect_header is not None:
                head, _, rest = it.partition("\n")
                if expect_header == "turn" and cur is not None:
                    cur.role = head.strip()
                elif expect_header == "tool" and in_tool is not None:
                    in_tool["name"] = head.strip()
                expect_header = None
                it = rest
            add_text(it)
        elif it == tok.turn_open_id:
            cur, in_tool, expect_header = ParsedTurn(""), None, "turn"
        elif it == tok.turn_close_id and cur is not None:
            if in_tool is not None:  # 닫히지 않은 도구 블록
                cur.blocks.append(in_tool)
                in_tool = None
            cur.complete = True
            turns.append(cur)
            cur = None
        elif it == tok.tool_open_id and cur is not None:
            in_tool, expect_header = {"type": "tool", "name": "", "text": "", "complete": False}, "tool"
        elif it == tok.tool_close_id and in_tool is not None:
            in_tool["complete"] = True
            cur.blocks.append(in_tool)
            in_tool = None
        elif it == tok.eos_id:
            break
    if cur is not None:
        if in_tool is not None:
            cur.blocks.append(in_tool)
        turns.append(cur)
    # 템플릿이 넣는 공백/개행 정리: 블록 앞뒤 개행, 닫는 토큰 앞 공백
    for t in turns:
        for b in t.blocks:
            b["text"] = b["text"].strip("\n")
            if b["text"].endswith(" "):
                b["text"] = b["text"][:-1]
    return turns


# 생성 시 기본 정지 토큰: 대화 블록 끝 또는 출력 종료
def chat_stop_ids(tok: Tokenizer) -> list[int]:
    return [tok.turn_close_id, tok.eos_id]

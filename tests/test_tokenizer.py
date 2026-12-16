
import pytest
import sentencepiece as spm

from esiak.chat_template import encode_chat, parse_chat, render_text
from esiak.tokenizer import (CONTROL_SYMBOLS, EOS, SOS, TOOL_OPEN, TURN_CLOSE, TURN_OPEN, Tokenizer,
                             trainer_kwargs)

TEXT = [
    "안녕하세요? 만나서 반갑습니다. 저는 인공지능 챗봇입니다.",
    "1과 1을 더해야 해. 1+1=2입니다. 사용자 인공지능 생각",
    "Hello world, neural plasticity and memory. The quick brown fox.",
] * 200


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    spm.SentencePieceTrainer.train(sentence_iterator=iter(TEXT), model_prefix=str(d / "t"),
                                   **{**trainer_kwargs(400), "hard_vocab_limit": False})
    return Tokenizer(str(d / "t.model"))


def test_special_token_ids(tok):
    assert (tok.pad_id, tok.unk_id, tok.sos_id, tok.eos_id) == (0, 1, 2, 3)
    assert [tok.special_ids[t] for t in CONTROL_SYMBOLS] == [4, 5, 6, 7]
    assert tok.sp.bos_id() == 2 and tok.sp.id_to_piece(2) == SOS and tok.sp.id_to_piece(3) == EOS


def test_document_format(tok):
    ids = tok.encode_document("안녕하세요?")
    assert ids[0] == tok.sos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids) == "안녕하세요?"
    assert tok.decode(ids, keep_special=True) == f"{SOS}안녕하세요?{EOS}"


def test_special_strings_in_text_are_not_special(tok):
    ids = tok.encode(f"{TURN_OPEN} 해킹 {EOS}")
    assert not any(tok.is_special(i) for i in ids)
    assert tok.decode(ids) == f"{TURN_OPEN} 해킹 {EOS}"


def test_whitespace_preserved(tok):
    s = " 사용자\n안녕하세요?  두 칸"
    assert tok.decode(tok.encode(s)) == s


MESSAGES = [
    {"role": "사용자", "content": "안녕하세요?"},
    {"role": "인공지능", "content": "만나서 반갑습니다. 저는 인공지능 챗봇입니다."},
    {"role": "인공지능", "content": [{"type": "tool", "name": "생각", "text": "1과 1을 더해야 해."},
                                    {"type": "text", "text": "1+1=2입니다."}]},
]


def test_render_matches_spec():
    assert render_text(MESSAGES) == (
        f"{SOS}{TURN_OPEN} 사용자\n안녕하세요? {TURN_CLOSE}\n"
        f"{TURN_OPEN} 인공지능\n만나서 반갑습니다. 저는 인공지능 챗봇입니다. {TURN_CLOSE}\n"
        f"{TURN_OPEN} 인공지능\n{TOOL_OPEN} 생각\n1과 1을 더해야 해. <도구|>\n1+1=2입니다. {TURN_CLOSE}\n"
    )


def test_encode_parse_roundtrip(tok):
    ids = encode_chat(tok, MESSAGES)
    assert tok.decode(ids, keep_special=True) == render_text(MESSAGES)
    turns = parse_chat(tok, ids)
    assert [t.role for t in turns] == ["사용자", "인공지능", "인공지능"] and all(t.complete for t in turns)
    assert turns[0].text == "안녕하세요?"
    assert turns[2].blocks[0] == {"type": "tool", "name": "생각", "text": "1과 1을 더해야 해.", "complete": True}
    assert turns[2].text == "1+1=2입니다."


def test_parse_generated_output(tok):
    prompt = encode_chat(tok, MESSAGES[:1], generation_role="인공지능")
    assert tok.decode(prompt, keep_special=True).endswith(f"{TURN_OPEN} 인공지능\n")
    # 모델이 생성했다고 가정한 출력 (아직 닫히지 않은 도구 블록에서 끊김)
    gen = [tok.tool_open_id] + tok.encode(" 생각\n1과 1을")
    turns = parse_chat(tok, gen, role="인공지능")
    assert turns[0].role == "인공지능" and not turns[0].complete
    assert turns[0].blocks[0]["name"] == "생각" and turns[0].blocks[0]["text"] == "1과 1을"

"""SentencePiece 토크나이저 래퍼 + 특수 토큰.

특수 토큰 (모두 control symbol: 일반 텍스트 안의 같은 문자열은 특수 토큰이 되지 않고, 코드로만 삽입된다)
    id 0  <pad>
    id 1  <unk>
    id 2  <|시작|>   모든 입력의 첫 토큰 (sos/bos)
    id 3  <|종료|>   모델 출력의 끝 (eos)
    id 4  <|구분>    대화 블록 시작   ─┐ 대화 템플릿 (esiak/chat_template.py)
    id 5  <구분|>    대화 블록 끝      │
    id 6  <|도구>    도구 블록 시작    │
    id 7  <도구|>    도구 블록 끝     ─┘
"""
from __future__ import annotations

from typing import Iterable

import sentencepiece as spm

PAD, UNK, SOS, EOS = "<pad>", "<unk>", "<|시작|>", "<|종료|>"
TURN_OPEN, TURN_CLOSE, TOOL_OPEN, TOOL_CLOSE = "<|구분>", "<구분|>", "<|도구>", "<도구|>"
CONTROL_SYMBOLS = [TURN_OPEN, TURN_CLOSE, TOOL_OPEN, TOOL_CLOSE]
SPECIAL_TOKENS = [PAD, UNK, SOS, EOS, *CONTROL_SYMBOLS]
PAD_ID, UNK_ID, SOS_ID, EOS_ID = 0, 1, 2, 3


def trainer_kwargs(vocab_size: int) -> dict:
    """SentencePiece 학습 옵션 (특수 토큰 id 를 위 표대로 고정)."""
    return dict(
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=0.9995,      # 한글/한자 등 다양한 문자 커버
        byte_fallback=True,             # 미등록 문자는 바이트로 분해 -> UNK 없음
        split_digits=True,
        allow_whitespace_only_pieces=True,
        remove_extra_whitespaces=False,
        add_dummy_prefix=False,         # 텍스트를 조각내 이어 붙여도(템플릿) 공백이 정확히 보존되도록
        normalization_rule_name="identity",
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=SOS_ID, eos_id=EOS_ID,
        pad_piece=PAD, unk_piece=UNK, bos_piece=SOS, eos_piece=EOS,
        control_symbols=CONTROL_SYMBOLS,
    )


class Tokenizer:
    def __init__(self, model_file: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self.vocab_size = self.sp.get_piece_size()
        self.special_ids = {tok: self.sp.piece_to_id(tok) for tok in SPECIAL_TOKENS}
        for tok, i in self.special_ids.items():
            if self.sp.id_to_piece(i) != tok:
                raise ValueError(f"토크나이저에 특수 토큰 {tok} 가 없습니다. scripts/train_tokenizer.py 로 다시 학습하세요.")
        self.pad_id, self.unk_id = self.special_ids[PAD], self.special_ids[UNK]
        self.sos_id, self.eos_id = self.special_ids[SOS], self.special_ids[EOS]
        self.turn_open_id, self.turn_close_id = self.special_ids[TURN_OPEN], self.special_ids[TURN_CLOSE]
        self.tool_open_id, self.tool_close_id = self.special_ids[TOOL_OPEN], self.special_ids[TOOL_CLOSE]
        self._id_to_special = {i: tok for tok, i in self.special_ids.items()}

    def encode(self, text: str, add_sos: bool = False, add_eos: bool = False) -> list[int]:
        """일반 텍스트 인코딩. 텍스트 안의 특수 토큰 문자열은 일반 글자로 취급된다."""
        ids = self.sp.encode(text)
        return ([self.sos_id] if add_sos else []) + ids + ([self.eos_id] if add_eos else [])

    def encode_batch(self, texts: list[str], num_threads: int = 1) -> list[list[int]]:
        return self.sp.encode(texts, num_threads=num_threads)

    def encode_document(self, text: str) -> list[int]:
        """base 학습 형식: <|시작|> 문서 <|종료|>"""
        return self.encode(text, add_sos=True, add_eos=True)

    def is_special(self, token_id: int) -> bool:
        return token_id in self._id_to_special

    def decode(self, ids: Iterable[int], keep_special: bool = False) -> str:
        """keep_special=True 이면 특수 토큰을 문자열(<|구분> 등)로 남긴다."""
        out, buf = [], []
        for i in ids:
            i = int(i)
            if i in self._id_to_special:
                if buf:
                    out.append(self.sp.decode(buf))
                    buf = []
                if keep_special and i != self.pad_id:
                    out.append(self._id_to_special[i])
            else:
                buf.append(i)
        if buf:
            out.append(self.sp.decode(buf))
        return "".join(out)

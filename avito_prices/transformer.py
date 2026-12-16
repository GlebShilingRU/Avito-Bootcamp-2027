from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer

from .candidates import MASK, find_candidates

MODEL_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MAX_LENGTH = 56
EMBEDDING_DIM = 96


def collect_contexts(dialogs, rows, fragments):
    """Варианты записи с одинаковым началом используют один контекст."""
    contexts, lookup, inverse = [], {}, []
    cursor = 0
    for row, dialog in enumerate(dialogs):
        candidates = find_candidates(dialog.messages)
        if not candidates:
            continue

        last_end = {}
        for index, start, end, _ in candidates:
            last_end[index, start] = end

        for index, start, _, fragment in candidates:
            if cursor >= len(rows) or rows[cursor] != row or fragments[cursor] != fragment:
                raise ValueError("Порядок кандидатов в признаках и контекстах различается")
            cursor += 1
            text = dialog.messages[index]["text"]
            stop = last_end[index, start]
            left, span, right = text[max(start - 80, 0):start], text[start:stop], text[stop:stop + 80]
            buyer = f"{left} «{span}» {right}"
            neighbors = dialog.messages[max(index - 1, 0):index] + dialog.messages[index + 1:index + 2]
            context = " ".join(
                f"{'продавец' if msg['side'] else 'покупатель'}: {msg['text'][:70]}"
                for msg in neighbors
            )
            key = (MASK.sub(" ", buyer), MASK.sub(" ", context))
            if key not in lookup:
                lookup[key] = len(contexts)
                contexts.append(key)
            inverse.append(lookup[key])

    if cursor != len(rows):
        raise ValueError("Число контекстов не совпало с числом кандидатов")
    return contexts, np.asarray(inverse, dtype=np.int32)


class ContextEncoder:
    def __init__(self, model_dir: Path, threads):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "encoder.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.batch_size = 96

    def encode(self, contexts):
        if not contexts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        # Сортировка по длине уменьшает число токенов дополнения в батче.
        order = sorted(range(len(contexts)), key=lambda i: sum(map(len, contexts[i])))
        hidden_size = self.session.get_outputs()[0].shape[-1]
        embeddings = np.empty((len(contexts), hidden_size), dtype=np.float32)
        for offset in range(0, len(order), self.batch_size):
            ids = order[offset:offset + self.batch_size]
            tokens = self.tokenizer.encode_batch([contexts[i] for i in ids])
            inputs = {
                "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
            }
            embeddings[ids] = self.session.run(["embedding"], inputs)[0]
        embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
        rng = np.random.default_rng(42)
        projection = rng.standard_normal((hidden_size, EMBEDDING_DIM)).astype(np.float32)
        projection /= np.sqrt(hidden_size)
        return embeddings @ projection

    def augment(self, frame, dialogs, rows, fragments):
        contexts, inverse = collect_contexts(dialogs, rows, fragments)
        semantic = self.encode(contexts)[inverse]
        columns = [f"encoder_{i:02d}" for i in range(semantic.shape[1])]
        extra = pd.DataFrame(semantic, columns=columns, index=frame.index)
        return pd.concat([frame, extra], axis=1), len(contexts)

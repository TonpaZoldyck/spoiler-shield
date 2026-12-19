"""Teacher training end to end on CPU with a tiny model built on the spot."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from spoiler_shield.cli import main
from spoiler_shield.data.schema import Example, write_jsonl
from spoiler_shield.models.teacher import Teacher, TeacherConfig, pair_text
from tests.conftest import make_synthetic

pytestmark = pytest.mark.train


def _tiny_model(path):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from tokenizers.trainers import WordPieceTrainer
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    corpus = [ex.sentence for ex in make_synthetic(n_titles=10, per_title=10)] + ["Show 1"]
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(
        corpus,
        WordPieceTrainer(
            vocab_size=300, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        ),
    )
    cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )
    BertTokenizer(tokenizer_object=tok, model_max_length=64).save_pretrained(path)
    config = BertConfig(
        vocab_size=tok.get_vocab_size(),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    BertForSequenceClassification(config).save_pretrained(path)


def test_pair_text_keeps_sentence_separate():
    ex = Example(
        example_id="a",
        source="gold",
        title_id="t",
        title="Coco",
        context="He sings.",
        sentence="Then he dies.",
    )
    assert pair_text(ex) == ("Coco. He sings.", "Then he dies.")
    bare = Example(example_id="b", source="gold", title_id="t", sentence="Then he dies.")
    assert pair_text(bare) == ("(no context)", "Then he dies.")


def test_teacher_learns_synthetic_task_and_cli_writes_report(tmp_path):
    model_dir = tmp_path / "tiny"
    _tiny_model(model_dir)
    rows = make_synthetic(n_titles=40, per_title=25)

    cfg = TeacherConfig(
        model_name=str(model_dir),
        max_length=48,
        batch_size=16,
        epochs=3,
        learning_rate=3e-3,
        device="cpu",
    )
    long = Example(
        example_id="long",
        source="gold",
        title_id="t",
        title="Show 1",
        context="It was great. " * 30,
        sentence="Mara dies in the finale. " * 40,
        label=1,
    )
    teacher = Teacher(cfg).fit([*rows[:800], long])
    assert teacher.predict_proba([long]).shape == (1,)  # over-long input is truncated, not fatal
    probs = teacher.predict_proba(rows[800:])
    labels = [ex.label for ex in rows[800:]]
    pos = [p for p, y in zip(probs, labels, strict=True) if y == 1]
    neg = [p for p, y in zip(probs, labels, strict=True) if y == 0]
    assert ((probs >= 0) & (probs <= 1)).all()
    assert sum(pos) / len(pos) > sum(neg) / len(neg) + 0.1  # it learned something

    data = tmp_path / "examples.jsonl"
    write_jsonl(data, rows)
    config = tmp_path / "teacher.yaml"
    config.write_text(
        f"model_name: {model_dir}\nmax_length: 48\nbatch_size: 16\nepochs: 1\n"
        "learning_rate: 3.0e-3\ndevice: cpu\ntarget_recall: 0.8\n"
    )
    out, report = tmp_path / "out", tmp_path / "report.md"
    args = [
        "train-teacher",
        "--config",
        str(config),
        "--data",
        str(data),
        "--out",
        str(out),
        "--report",
        str(report),
    ]
    assert main(args) == 0
    assert "| teacher |" in report.read_text()
    meta = json.loads((out / "training.json").read_text())
    assert meta["history"][0]["epoch"] == 1 and "pr_auc" in meta["validation"]
    assert (out / "config.json").exists()

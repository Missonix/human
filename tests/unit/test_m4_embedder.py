import asyncio
import json
import subprocess
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime
from hashlib import sha256
from math import hypot
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import pytest

from human.core.clock import TZ, RealClock, SimClock, TaskCancelled
from human.core.errors import CassetteMiss, ConfigError, EmbeddingFailure
from human.llm import embedder as embedding
from human.llm.embedder import (
    BGE_M3_FINGERPRINT,
    FakeEmbedder,
    LocalOnnxEmbedder,
    RecordedEmbedder,
    require_embedding_fingerprint,
    run_embedding,
)

_FIXTURE = Path(__file__).parents[1] / "fixtures/embeddings/m4_bge_m3_vectors.json"
_FINGERPRINT = (
    "bge-m3:Xenova/bge-m3@4de13258303883538bd53b696b452bf8099f0858:"
    "onnx/model_quantized.onnx:cls-l2:1024"
)
_REVISION = "4de13258303883538bd53b696b452bf8099f0858"
_SHORT_FINGERPRINT = _FINGERPRINT.replace(_REVISION, _REVISION[:12])
_REQUIRED_FILES = [
    "onnx/model_quantized.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]
_MODEL_STENCIL = {name: f"test model file: {name}".encode() for name in _REQUIRED_FILES}
_QUERY = "你室友考研怎么样了"
_DOCUMENT = "我室友在考研，最近每天都在图书馆刷真题，宿舍里大家都轻手轻脚的"


class _OnnxBackend:
    def __init__(self) -> None:
        self.downloads: list[dict[str, object]] = []
        self.hub_imports = 0
        self.registrations: list[dict[str, object]] = []
        self.loads: list[dict[str, object]] = []
        self.embeds: list[tuple[str, int, Sequence[str]]] = []
        self.bad_result = False
        self.inference_error: Exception | None = None
        self.bad_download_file: str | None = None

    def import_module(self, name: str) -> SimpleNamespace:
        backend = self
        if name == "fastembed":

            class TextEmbedding:
                @classmethod
                def add_custom_model(cls, **settings: object) -> None:
                    assert not backend.registrations, "重复注册锁定模型"
                    backend.registrations.append(settings)

                def __init__(self, **settings: object) -> None:
                    assert settings["local_files_only"] is True
                    assert all(
                        (Path(str(settings["specific_model_path"])) / file).is_file()
                        for file in _REQUIRED_FILES
                    )
                    backend.loads.append(settings)

                def query_embed(
                    self, texts: Sequence[str], **kwargs: object
                ) -> Iterator[list[float]]:
                    backend.embeds.append(("query", get_ident(), texts))
                    if backend.inference_error is not None:
                        raise backend.inference_error
                    for _ in texts:
                        yield [1.0] if backend.bad_result else [1.0, *([0.0] * 1023)]

                def passage_embed(
                    self, texts: Sequence[str], **kwargs: object
                ) -> Iterator[list[float]]:
                    backend.embeds.append(("doc", get_ident(), texts))
                    for _ in texts:
                        yield [0.0, 1.0, *([0.0] * 1022)]

            return SimpleNamespace(TextEmbedding=TextEmbedding)
        if name == "fastembed.common.model_description":
            return SimpleNamespace(ModelSource=SimpleNamespace, PoolingType={"CLS": "cls-pooling"})
        if name == "huggingface_hub":
            self.hub_imports += 1
            return SimpleNamespace(snapshot_download=self.snapshot_download)
        raise AssertionError(name)

    def snapshot_download(self, **settings: object) -> str:
        self.downloads.append(settings)
        snapshot = _snapshot_path(Path(str(settings["cache_dir"])))
        _write_model_files(snapshot)
        if self.bad_download_file is not None:
            _tamper_file(snapshot / self.bad_download_file)
        return str(snapshot)


def _snapshot_path(cache: Path) -> Path:
    return cache / "models--Xenova--bge-m3" / "snapshots" / _REVISION


def _write_model_files(directory: Path) -> None:
    for file, content in _MODEL_STENCIL.items():
        path = directory / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def _tamper_file(path: Path) -> None:
    original = path.read_bytes()
    path.write_bytes(b"!" + original[1:])


@pytest.fixture
def onnx_backend(monkeypatch: pytest.MonkeyPatch) -> _OnnxBackend:
    backend = _OnnxBackend()
    modules: dict[str, SimpleNamespace] = {}

    def import_optional_module(name: str) -> SimpleNamespace:
        if name not in modules:
            modules[name] = backend.import_module(name)
        return modules[name]

    monkeypatch.setattr(embedding, "import_module", import_optional_module)
    monkeypatch.setattr(
        embedding,
        "_BGE_M3_FILES",
        {name: (len(data), sha256(data).hexdigest()) for name, data in _MODEL_STENCIL.items()},
    )
    return backend


async def _embed_on_clock(
    clock: RealClock, model: LocalOnnxEmbedder, texts: Sequence[str], *, documents: bool = False
) -> list[list[float]]:
    finished = asyncio.Event()

    async def participant() -> list[list[float]]:
        try:
            method = model.embed_documents if documents else model.embed_queries
            return await method(texts)
        finally:
            finished.set()

    handle = clock.spawn(participant(), name="local-onnx")
    await asyncio.wait_for(finished.wait(), timeout=2)
    return handle.result()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_type", [RuntimeError, OSError, Exception, None], ids=["runtime", "os", "backend", "onnx"]
)
async def test_onnx_converts_transient_inference_failure_and_remains_callable(
    tmp_path: Path,
    onnx_backend: _OnnxBackend,
    error_type: type[Exception] | None,
    native_onnx_error: type[Exception],
) -> None:
    error = (error_type or native_onnx_error)("inference")
    _write_model_files(_snapshot_path(tmp_path))
    clock = RealClock()
    try:
        model = LocalOnnxEmbedder(clock, cache_dir=tmp_path)
        onnx_backend.inference_error = error
        with pytest.raises(EmbeddingFailure) as failure:
            await _embed_on_clock(clock, model, [_QUERY])
        assert failure.value.__cause__ is error
        onnx_backend.inference_error = None
        assert len((await _embed_on_clock(clock, model, [_QUERY]))[0]) == 1024
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [ConfigError, TaskCancelled, TypeError, NotImplementedError])
async def test_embedding_boundary_preserves_non_inference_errors(
    error_type: type[Exception],
) -> None:
    async def fail(texts: Sequence[str]) -> list[list[float]]:
        raise error_type("invalid request")

    with pytest.raises(error_type):
        await run_embedding(fail, [_QUERY])


@pytest.mark.asyncio
async def test_recording_uses_exact_fingerprint_and_requires_text_key() -> None:
    model = RecordedEmbedder(_FIXTURE)
    assert model.fingerprint == BGE_M3_FINGERPRINT == _FINGERPRINT
    assert model.dimension == 1024
    query, document = (
        (await model.embed_queries([_QUERY]))[0],
        (await model.embed_documents([_DOCUMENT]))[0],
    )
    assert len(query) == len(document) == 1024
    assert hypot(*query) == pytest.approx(1)
    assert sum(left * right for left, right in zip(query, document, strict=True)) == pytest.approx(
        0.7666, abs=0.0001
    )
    query[0] = 999.0
    assert (await model.embed_queries([_QUERY]))[0][0] != query[0]
    assert await model.embed_documents([]) == []
    with pytest.raises(CassetteMiss, match="第 2 条文本"):
        await model.embed_documents([_DOCUMENT, "从未录制的新文本"])


def test_fingerprint_rejects_different_coordinate_systems_even_with_same_dimension() -> None:
    recorded = RecordedEmbedder(_FIXTURE)
    require_embedding_fingerprint(recorded, None)
    require_embedding_fingerprint(recorded, _FINGERPRINT)
    with pytest.raises(ConfigError, match="嵌入指纹不匹配"):
        require_embedding_fingerprint(recorded, _SHORT_FINGERPRINT)
    with pytest.raises(ConfigError, match="嵌入指纹不匹配"):
        require_embedding_fingerprint(FakeEmbedder(dimension=recorded.dimension), _FINGERPRINT)


@pytest.fixture(scope="module")
def sample_recording() -> dict[str, object]:
    recorded = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return {**recorded, "vectors": {_QUERY: recorded["vectors"][_QUERY]}}


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("repo_id", "fake/bge-m3"),
        ("revision", _REVISION[:-1]),
        ("model_file", "onnx/other.onnx"),
        ("output_name", "sentence_embedding"),
        ("pooling", "MEAN"),
        ("normalized", 1),
        ("dimension", 2),
        ("dimension", 1024.0),
        ("fingerprint", _SHORT_FINGERPRINT),
        ("fingerprint", f"recorded:{_FINGERPRINT}"),
    ],
)
def test_recording_refuses_metadata_which_disagrees_with_model_fingerprint(
    key: str, invalid: object, sample_recording: dict[str, object], tmp_path: Path
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({**sample_recording, key: invalid}), encoding="utf-8")
    with pytest.raises(ConfigError, match=key):
        RecordedEmbedder(path)


@pytest.mark.parametrize(
    "vector",
    [[1.0, 0.0], [0.0] * 1024, [float("nan"), *([0.0] * 1023)], [2.0, *([0.0] * 1023)]],
    ids=["short unit vector", "zero norm", "nonfinite", "nonunit"],
)
def test_recording_refuses_bad_vectors_even_with_correct_metadata(
    vector: list[float], sample_recording: dict[str, object], tmp_path: Path
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({**sample_recording, "vectors": {_QUERY: vector}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="维度或归一化无效"):
        RecordedEmbedder(path)


@pytest.mark.asyncio
async def test_fake_queries_and_documents_remain_deterministic_and_normalized() -> None:
    model = FakeEmbedder(dimension=16)
    query = (await model.embed_queries([_QUERY]))[0]
    document = (await model.embed_documents([_DOCUMENT]))[0]
    assert model.fingerprint == "fake:shake256-l2:16"
    assert await model.embed([_QUERY, _DOCUMENT]) == [query, document]
    assert query != document
    assert hypot(*query) == pytest.approx(1)
    assert hypot(*document) == pytest.approx(1)


@pytest.mark.asyncio
async def test_empty_or_wrong_revision_offline_cache_never_queries_hub(
    tmp_path: Path, onnx_backend: _OnnxBackend
) -> None:
    _write_model_files(_snapshot_path(tmp_path).with_name("wrong-revision"))
    clock = RealClock()
    try:
        model = LocalOnnxEmbedder(clock, cache_dir=tmp_path, local_files_only=True)
        with pytest.raises(ConfigError, match=f"{_REVISION}.*缺少文件.*model_quantized.onnx"):
            await _embed_on_clock(clock, model, [_QUERY])
        assert onnx_backend.registrations == []
        assert onnx_backend.hub_imports == 0
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_pinned_cache_and_explicit_local_path_load_offline_and_register_once(
    tmp_path: Path, onnx_backend: _OnnxBackend
) -> None:
    cache = tmp_path / "cached"
    snapshot = _snapshot_path(cache)
    manual_snapshot = tmp_path / "manual"
    _write_model_files(snapshot)
    _write_model_files(manual_snapshot)
    clock = RealClock()
    try:
        automatic = LocalOnnxEmbedder(clock, cache_dir=cache)
        explicit = LocalOnnxEmbedder(
            clock,
            cache_dir=tmp_path / "empty",
            local_files_only=True,
            specific_model_path=manual_snapshot,
        )
        queries = await _embed_on_clock(clock, automatic, [_QUERY, _QUERY])
        documents = await _embed_on_clock(clock, explicit, [_DOCUMENT], documents=True)
        assert [item[0] for item in onnx_backend.embeds] == ["query", "doc"]
        worker_threads = {item[1] for item in onnx_backend.embeds}
        assert len(worker_threads) == 1 and get_ident() not in worker_threads
        assert len(queries) == 2 and len(documents) == 1
        assert all(len(row) == 1024 and hypot(*row) == 1 for row in queries + documents)
        assert onnx_backend.hub_imports == 0
        assert len(onnx_backend.registrations) == 1
        registration = onnx_backend.registrations[0]
        assert registration["sources"].hf == "Xenova/bge-m3"
        assert registration["model_file"] == "onnx/model_quantized.onnx"
        assert registration["output_name"] == "last_hidden_state"
        assert registration["pooling"] == "cls-pooling"
        assert registration["normalization"] is True
        assert registration["dim"] == 1024
        assert [load["specific_model_path"] for load in onnx_backend.loads] == [
            str(snapshot),
            str(manual_snapshot),
        ]
        onnx_backend.bad_result = True
        with pytest.raises(ConfigError, match="无效的向量数量、维度或归一化"):
            await _embed_on_clock(clock, automatic, [_QUERY])
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_opted_in_download_sends_only_five_files_at_pinned_revision(
    tmp_path: Path, onnx_backend: _OnnxBackend
) -> None:
    clock = RealClock()
    try:
        model = LocalOnnxEmbedder(clock, cache_dir=tmp_path, local_files_only=False)
        await _embed_on_clock(clock, model, [_QUERY])
        await _embed_on_clock(clock, model, [_DOCUMENT], documents=True)
        assert onnx_backend.downloads == [
            {
                "repo_id": "Xenova/bge-m3",
                "revision": _REVISION,
                "allow_patterns": _REQUIRED_FILES,
                "cache_dir": str(tmp_path),
            }
        ]
        assert len(onnx_backend.loads) == 1
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", _REQUIRED_FILES)
@pytest.mark.parametrize("source", ["explicit", "pinned", "downloaded"])
async def test_load_rejects_same_size_tampering_of_each_pinned_model_file(
    tmp_path: Path, onnx_backend: _OnnxBackend, filename: str, source: str
) -> None:
    cache = tmp_path / "cache"
    explicit_path = tmp_path / "explicit"
    clock = RealClock()
    try:
        model = LocalOnnxEmbedder(
            clock,
            cache_dir=cache,
            local_files_only=source != "downloaded",
            specific_model_path=explicit_path if source == "explicit" else None,
        )
        if source == "downloaded":
            onnx_backend.bad_download_file = filename
        else:
            snapshot = explicit_path if source == "explicit" else _snapshot_path(cache)
            _write_model_files(snapshot)
            _tamper_file(snapshot / filename)
        with pytest.raises(ConfigError, match=f"{filename}.*SHA-256"):
            await _embed_on_clock(clock, model, [_QUERY])
        assert onnx_backend.loads == onnx_backend.registrations == []
        assert onnx_backend.hub_imports == (source == "downloaded")
    finally:
        await clock.close()


@pytest.mark.asyncio
async def test_load_refuses_wrong_file_length_before_opening_onnx(
    tmp_path: Path, onnx_backend: _OnnxBackend
) -> None:
    snapshot = _snapshot_path(tmp_path)
    _write_model_files(snapshot)
    (snapshot / "config.json").write_bytes(b"too short")
    clock = RealClock()
    try:
        model = LocalOnnxEmbedder(clock, cache_dir=tmp_path)
        with pytest.raises(ConfigError, match="config.json.*长度"):
            await _embed_on_clock(clock, model, [_QUERY])
        assert onnx_backend.loads == []
    finally:
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["specific", "explicit", "env", "temp"])
async def test_model_cache_resolution_is_lazy_and_honors_precedence(
    source: str, tmp_path: Path, onnx_backend: _OnnxBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_thread = get_ident()

    def temp_directory() -> str:
        assert source == "temp" and get_ident() != loop_thread
        return str(tmp_path)

    monkeypatch.setattr(embedding, "gettempdir", temp_directory)
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    clock = RealClock()
    try:
        cache = tmp_path / ("fastembed_cache" if source == "temp" else source)
        model = LocalOnnxEmbedder(
            clock,
            cache_dir=cache if source == "explicit" else None,
            specific_model_path=cache if source == "specific" else None,
        )
        if source in {"specific", "explicit", "env"}:
            env_cache = cache if source == "env" else tmp_path / "unusable-env"
            monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(env_cache))
        snapshot = cache if source == "specific" else _snapshot_path(cache)
        _write_model_files(snapshot)
        await _embed_on_clock(clock, model, [_QUERY])
        assert onnx_backend.loads[0]["specific_model_path"] == str(snapshot)
    finally:
        await clock.close()


def test_sim_clock_refuses_local_onnx_before_optional_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_import(name: str) -> None:
        pytest.fail(f"SimClock 导入了 {name}")

    monkeypatch.setattr(embedding, "import_module", fail_import)
    with pytest.raises(ConfigError, match="SimClock"):
        LocalOnnxEmbedder(SimClock(datetime(2026, 12, 1, 8, tzinfo=TZ)))


def test_base_package_and_replay_work_without_any_embedding_extras() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio
import sys
from importlib.abc import MetaPathFinder

attempted = []
class WithoutExtra(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'fastembed', 'huggingface_hub', 'numpy'}:
            attempted.append(fullname)
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, WithoutExtra())
from human.core.clock import RealClock
from human.core.errors import ConfigError
from human.llm.embedder import FakeEmbedder, LocalOnnxEmbedder, RecordedEmbedder

async def scenario():
    assert len((await FakeEmbedder().embed_queries(['室友']))[0]) == 1024
    recording = RecordedEmbedder(sys.argv[1])
    assert len((await recording.embed_queries([sys.argv[2]]))[0]) == 1024
    clock = RealClock()
    try:
        model = LocalOnnxEmbedder(clock)
        assert attempted == []
        finished = asyncio.Event()
        async def embed():
            try:
                return await model.embed_queries(['室友'])
            finally:
                finished.set()
        participant = clock.spawn(embed(), name='without-extras')
        await asyncio.wait_for(finished.wait(), timeout=2)
        try:
            participant.result()
        except ConfigError as error:
            assert 'uv sync --extra embed' in str(error)
        else:
            raise AssertionError('missing extra must fail explicitly')
        assert attempted == ['fastembed'], attempted
    finally:
        await clock.close()

asyncio.run(scenario())
""",
            str(_FIXTURE),
            _QUERY,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr

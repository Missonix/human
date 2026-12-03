"""Embedding interface, deterministic fixtures, and the pinned local ONNX model."""

import json
from collections.abc import Awaitable, Callable, Iterable, Sequence
from hashlib import file_digest, shake_256
from importlib import import_module
from math import hypot, isclose, isfinite
from os import fstat, getenv
from pathlib import Path
from struct import iter_unpack
from tempfile import gettempdir
from threading import Lock
from typing import Protocol, cast

from human.core.clock import Clock, SimClock, TaskCancelled
from human.core.errors import CassetteMiss, ConfigError, EmbeddingFailure, HumanError

BGE_M3_REPO_ID = "Xenova/bge-m3"
BGE_M3_REVISION = "4de13258303883538bd53b696b452bf8099f0858"
BGE_M3_MODEL_FILE = "onnx/model_quantized.onnx"
BGE_M3_OUTPUT_NAME = "last_hidden_state"
BGE_M3_POOLING = "CLS"
BGE_M3_NORMALIZED = True
BGE_M3_DIMENSION = 1024
BGE_M3_FINGERPRINT = (
    f"bge-m3:{BGE_M3_REPO_ID}@{BGE_M3_REVISION}:{BGE_M3_MODEL_FILE}:cls-l2:{BGE_M3_DIMENSION}"
)
_BGE_M3_FILES = {
    BGE_M3_MODEL_FILE: (
        569_694_530,
        "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d",
    ),
    "config.json": (770, "734a79bf12d388c1467a4e3ab625f45de7f6906cffcfb93a1eca1787504bed95"),
    "tokenizer.json": (
        17_082_821,
        "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    ),
    "tokenizer_config.json": (
        1_173,
        "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4",
    ),
    "special_tokens_map.json": (
        964,
        "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
    ),
}
_BGE_M3_METADATA = {
    "repo_id": BGE_M3_REPO_ID,
    "revision": BGE_M3_REVISION,
    "model_file": BGE_M3_MODEL_FILE,
    "output_name": BGE_M3_OUTPUT_NAME,
    "pooling": BGE_M3_POOLING,
    "normalized": BGE_M3_NORMALIZED,
    "dimension": BGE_M3_DIMENSION,
    "fingerprint": BGE_M3_FINGERPRINT,
}
_MODEL_NAME = f"human-bge-m3-{BGE_M3_REVISION[:12]}"
_REGISTRATION_LOCK = Lock()
_REGISTERED_EMBEDDING_CLASSES: set[object] = set()
_OPTIONAL_DEPENDENCY_ERROR = "本地 ONNX 嵌入需要可选依赖 [embed]，请运行 uv sync --extra embed。"


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def fingerprint(self) -> str: ...

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _execution_failure(error: Exception) -> bool:
    # ONNX Runtime's pybind exceptions, including EPFail and RuntimeException,
    # derive from Exception. Inspect their origin without importing an optional dependency.
    return not isinstance(error, NotImplementedError) and (
        isinstance(error, (RuntimeError, OSError))
        or type(error).__module__.partition(".")[0] == "onnxruntime"
    )


async def run_embedding(
    method: Callable[[Sequence[str]], Awaitable[list[list[float]]]], texts: Sequence[str]
) -> list[list[float]]:
    """Normalize retryable inference failures from installed and injected embedders."""
    try:
        return await method(texts)
    except Exception as error:
        if _execution_failure(error):
            raise EmbeddingFailure() from error
        raise


def require_embedding_fingerprint(embedder: Embedder, expected_fingerprint: str | None) -> None:
    """Allow an empty store, and refuse to mix vectors from different coordinates."""
    if expected_fingerprint is not None and embedder.fingerprint != expected_fingerprint:
        raise ConfigError(
            f"嵌入指纹不匹配，已存指纹 {expected_fingerprint!r}，当前指纹 {embedder.fingerprint!r}。"
        )


class FakeEmbedder:
    def __init__(self, dimension: int = BGE_M3_DIMENSION) -> None:
        if dimension <= 0:
            raise ValueError("向量维度必须为正整数。")
        self.dimension = dimension
        self.fingerprint = f"fake:shake256-l2:{dimension}"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            digest = shake_256(text.encode("utf-8")).digest(self.dimension * 4)
            vector = [float(value) + 0.5 for (value,) in iter_unpack(">i", digest)]
            norm = hypot(*vector)
            result.append([value / norm for value in vector])
        return result


def _valid_vector(vector: Sequence[float], dimension: int) -> bool:
    return (
        len(vector) == dimension
        and all(isfinite(value) for value in vector)
        and isclose(hypot(*vector), 1.0, abs_tol=1e-5)
    )


class RecordedEmbedder:
    """Replay precomputed vectors from an explicit recording path."""

    def __init__(self, path: str | Path) -> None:
        try:
            recording: object = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ConfigError(f"无法读取嵌入回放文件 {path}。") from error
        if not isinstance(recording, dict):
            raise ConfigError("嵌入回放文件必须是 JSON 对象。")
        for key, expected in _BGE_M3_METADATA.items():
            value = recording.get(key)
            if type(value) is not type(expected) or value != expected:
                raise ConfigError(f"嵌入回放文件的 {key} 与锁定的 BGE-M3 规格不符。")
        vectors = recording.get("vectors")
        if not isinstance(vectors, dict):
            raise ConfigError("嵌入回放文件缺少有效的 vectors 对象。")
        self.fingerprint = BGE_M3_FINGERPRINT
        self.dimension = BGE_M3_DIMENSION
        self._vectors: dict[str, tuple[float, ...]] = {}
        for index, (key, values) in enumerate(vectors.items(), start=1):
            if not isinstance(values, list) or any(
                type(value) not in (int, float) for value in values
            ):
                raise ConfigError(f"嵌入回放文件第 {index} 个向量须为数字列表。")
            try:
                vector = tuple(float(value) for value in values)
            except OverflowError:
                raise ConfigError(f"嵌入回放文件第 {index} 个向量含超范围数值。") from None
            if not _valid_vector(vector, self.dimension):
                raise ConfigError(f"嵌入回放文件第 {index} 个向量维度或归一化无效。")
            self._vectors[key] = vector

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for index, text in enumerate(texts, start=1):
            try:
                result.append(list(self._vectors[text]))
            except KeyError:
                raise CassetteMiss(f"嵌入回放缺少第 {index} 条文本的录制向量。") from None
        return result


class _EmbeddingModel(Protocol):
    def query_embed(
        self, texts: Sequence[str], *, batch_size: int
    ) -> Iterable[Iterable[float]]: ...

    def passage_embed(
        self, texts: Sequence[str], *, batch_size: int
    ) -> Iterable[Iterable[float]]: ...


def _verify_model_files(directory: Path) -> None:
    for filename, (size, sha256) in _BGE_M3_FILES.items():
        path = directory / filename
        try:
            with path.open("rb") as source:
                if fstat(source.fileno()).st_size != size:
                    raise ConfigError(f"BGE-M3 模型文件 {path} 的长度与锁定修订不符。")
                if file_digest(source, "sha256").hexdigest() != sha256:
                    raise ConfigError(f"BGE-M3 模型文件 {path} 的 SHA-256 与锁定修订不符。")
        except OSError as error:
            raise ConfigError(f"无法读取 BGE-M3 模型文件 {path}。") from error


class LocalOnnxEmbedder:
    """Load and run BGE-M3 on the clock executor, using the pinned snapshot only."""

    dimension = BGE_M3_DIMENSION
    fingerprint = BGE_M3_FINGERPRINT

    def __init__(
        self,
        clock: Clock,
        *,
        cache_dir: str | Path | None = None,
        local_files_only: bool = True,
        specific_model_path: str | Path | None = None,
    ) -> None:
        if isinstance(clock, SimClock):
            raise ConfigError(
                "SimClock 不能使用本地 ONNX 嵌入，请显式传入 FakeEmbedder 或 RecordedEmbedder。"
            )
        self._clock = clock
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._specific_model_path = specific_model_path
        self._model: _EmbeddingModel | None = None

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, queries=True)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, queries=False)

    async def _embed(self, texts: Sequence[str], *, queries: bool) -> list[list[float]]:
        if not texts:
            return []
        return await self._clock.run_blocking(self._infer, tuple(texts), queries=queries)

    def _infer(self, texts: tuple[str, ...], *, queries: bool) -> list[list[float]]:
        try:
            if self._model is None:
                self._model = self._load_model()
        except Exception as error:
            if _execution_failure(error):
                raise EmbeddingFailure() from error
            raise
        embed_texts = self._model.query_embed if queries else self._model.passage_embed
        try:
            result = [[float(value) for value in row] for row in embed_texts(texts, batch_size=32)]
        except (
            HumanError,
            TaskCancelled,
            AssertionError,
            AttributeError,
            ImportError,
            LookupError,
            NameError,
            NotImplementedError,
            TypeError,
            ValueError,
        ):
            raise
        except Exception as error:
            raise EmbeddingFailure() from error
        if len(result) != len(texts) or any(
            not _valid_vector(row, self.dimension) for row in result
        ):
            raise ConfigError("本地 ONNX 嵌入返回了无效的向量数量、维度或归一化结果。")
        return result

    def _load_model(self) -> _EmbeddingModel:
        try:
            fastembed = import_module("fastembed")
            descriptions = import_module("fastembed.common.model_description")
        except ImportError as error:
            raise ConfigError(_OPTIONAL_DEPENDENCY_ERROR) from error

        specific_path = (
            Path(self._specific_model_path).expanduser()
            if self._specific_model_path is not None
            else None
        )
        cache_dir = self._cache_path(specific_path)
        path = self._model_path(cache_dir, specific_path)
        _verify_model_files(path)
        text_embedding = fastembed.TextEmbedding
        with _REGISTRATION_LOCK:
            if text_embedding not in _REGISTERED_EMBEDDING_CLASSES:
                text_embedding.add_custom_model(
                    model=_MODEL_NAME,
                    sources=descriptions.ModelSource(hf=BGE_M3_REPO_ID),
                    dim=self.dimension,
                    model_file=BGE_M3_MODEL_FILE,
                    output_name=BGE_M3_OUTPUT_NAME,
                    pooling=descriptions.PoolingType[BGE_M3_POOLING],
                    normalization=BGE_M3_NORMALIZED,
                )
                _REGISTERED_EMBEDDING_CLASSES.add(text_embedding)
        try:
            return cast(
                _EmbeddingModel,
                text_embedding(
                    model_name=_MODEL_NAME,
                    cache_dir=str(cache_dir),
                    specific_model_path=str(path),
                    local_files_only=True,
                    threads=4,
                ),
            )
        except ValueError as error:
            raise ConfigError(f"无法从 {path} 加载锁定的 BGE-M3 ONNX 模型。") from error

    def _cache_path(self, specific_path: Path | None) -> Path:
        if self._cache_dir is not None:
            return Path(self._cache_dir).expanduser()
        if specific_path is not None:
            return specific_path
        if (configured_cache := getenv("FASTEMBED_CACHE_PATH")) is not None:
            return Path(configured_cache).expanduser()
        return Path(gettempdir()) / "fastembed_cache"

    def _model_path(self, cache_dir: Path, specific_path: Path | None) -> Path:
        snapshot = (
            cache_dir
            / f"models--{BGE_M3_REPO_ID.replace('/', '--')}"
            / "snapshots"
            / BGE_M3_REVISION
        )
        path = specific_path or snapshot
        missing = [file for file in _BGE_M3_FILES if not (path / file).is_file()]
        if not missing:
            return path
        if specific_path is not None or self._local_files_only:
            raise ConfigError(f"BGE-M3 本地模型目录 {path} 缺少文件 {'、'.join(missing)}。")
        try:
            hub = import_module("huggingface_hub")
        except ImportError as error:
            raise ConfigError(_OPTIONAL_DEPENDENCY_ERROR) from error
        try:
            downloaded = Path(
                hub.snapshot_download(
                    repo_id=BGE_M3_REPO_ID,
                    revision=BGE_M3_REVISION,
                    allow_patterns=list(_BGE_M3_FILES),
                    cache_dir=str(cache_dir),
                )
            )
        except (OSError, ValueError) as error:
            raise ConfigError(f"无法下载 BGE-M3 锁定修订 {BGE_M3_REVISION}。") from error
        missing = [file for file in _BGE_M3_FILES if not (downloaded / file).is_file()]
        if missing:
            raise ConfigError(f"BGE-M3 下载的模型目录 {downloaded} 缺少文件 {'、'.join(missing)}。")
        return downloaded

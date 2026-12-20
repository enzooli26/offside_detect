"""Verified local ONNX assets and lazily cached CPU sessions."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


@dataclass(frozen=True)
class Weights:
    path: Path
    url: str
    size: int
    checksum: str
    label: str

    def verify(self, data):
        if len(data) != self.size or sha256(data).hexdigest() != self.checksum:
            raise ValueError(f"{self.label} 模型校验失败，请重新下载。")
        return data

    def status(self):
        if find_spec("onnxruntime") is None:
            return dict(
                ready=False, download=False, message="请安装 onnxruntime 后重启工作台。"
            )
        try:
            if self.path.stat().st_size == self.size:
                self.verify(self.path.read_bytes())
                return dict(ready=True, download=False, message=f"{self.label} 已就绪")
        except (OSError, ValueError):
            pass
        if self.path.exists():
            return dict(
                ready=False,
                download=False,
                message=f"请移走无效模型 {self.path.as_posix()} 后刷新。",
            )
        return dict(
            ready=False,
            download=True,
            message=f"{self.label} · {self.size / 1e6:.1f} MB",
        )

    def install(self):
        if self.path.exists():
            self.verify(self.path.read_bytes())
            return
        # Fixed revision on both hosts, same byte count and pinned digest.
        for url in (self.url, self.url.replace("huggingface.co", "hf-mirror.com")):
            try:
                with urlopen(url, timeout=25) as source:
                    data = self.verify(source.read(self.size + 1))
                break
            except OSError:
                continue
        else:
            raise ValueError("无法下载模型，请检查网络后重试。")
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
            tmp.write(data)
        path = Path(tmp.name)
        try:
            self.path.hardlink_to(path)
        except FileExistsError:
            self.verify(self.path.read_bytes())
        finally:
            path.unlink(missing_ok=True)

    @lru_cache(maxsize=2)
    def session(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(
            self.verify(self.path.read_bytes()),
            opts,
            providers=["CPUExecutionProvider"],
        )

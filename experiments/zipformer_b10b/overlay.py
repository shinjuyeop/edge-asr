"""ASR 실험용 빌드를 별도 경로에 놓고 설치된 Python 및 ORT를 재사용한다."""

import argparse
import shutil
import sysconfig
from pathlib import Path


def prepare(official, extension, output):
    """같은 v2.0.1의 Python recognizer와 배포 ORT를 보존한다."""
    library = output / "sherpa_onnx" / "lib"
    library.mkdir(parents=True, exist_ok=False)
    package = library.parent
    (package / "online_recognizer.py").symlink_to(
        (official / "online_recognizer.py").resolve(strict=True)
    )
    (library / "libonnxruntime.so").symlink_to(
        (official / "lib/libonnxruntime.so").resolve(strict=True)
    )
    shutil.copy2(extension, library / ("_sherpa_onnx" + sysconfig.get_config_var("EXT_SUFFIX")))
    (package / "__init__.py").write_text(
        "from .lib._sherpa_onnx import OnlineStream, git_sha1, onnxruntime_version, version\n"
        "from .online_recognizer import OnlineRecognizer\n"
        "__version__ = version\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official", type=Path)
    parser.add_argument("extension", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.official, args.extension, args.output)


if __name__ == "__main__":
    main()
